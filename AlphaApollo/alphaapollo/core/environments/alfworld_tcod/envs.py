"""Threaded, per-game TextWorld environment vector for native TCOD."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from typing import Any, Dict, List, Tuple

import numpy as np

from .prompts import extract_task, format_history, format_observation


def _make_alfworld_env(game_file: str):
    """Create the same Alfred TextWorld environment as released TCOD."""

    try:
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler,
            AlfredExpert,
            AlfredExpertType,
        )
    except Exception as exc:  # pragma: no cover - depends on optional benchmark install
        raise ImportError(
            "Native TCOD ALFWorld requires the alfworld and textworld packages."
        ) from exc

    expert = AlfredExpert(expert_type=AlfredExpertType.HANDCODED)
    request_infos = textworld.EnvInfos(
        description=True, inventory=True, admissible_commands=True
    )
    env_id = textworld.gym.register_game(
        game_file, request_infos, wrappers=[AlfredDemangler(), expert]
    )
    return textworld.gym.make(env_id)


class AlfWorldVectorEnv:
    """One independent TextWorld process per sampled ALFWorld game.

    TextWorld game instances are not shared between samples.  The class keeps
    an executor only for concurrent reset/step calls; all state is owned by an
    individual environment object and is released on the next reset or close.
    """

    def __init__(self, seed: int = 0, env_num: int = 1, group_n: int = 1, is_train: bool = True, env_config=None):
        self.batch_size = int(env_num) * int(group_n)
        self.max_steps = int(env_config.max_steps)
        self.is_train = is_train
        self._envs: List[Any | None] = [None] * self.batch_size
        self._data_sources: List[str] = ["alfworld"] * self.batch_size
        self._step_counts = np.zeros(self.batch_size, dtype=np.int32)
        self._active_count = 0
        self._textworld_lock = threading.Lock()
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=min(self.batch_size, 64)
        )
        self._loop = asyncio.new_event_loop()
        self._closed = False

    @staticmethod
    def _commands(info: Dict[str, Any]) -> List[str]:
        commands = info.get("admissible_commands", [])
        return commands[0] if commands and isinstance(commands[0], list) else commands

    def _close_one(self, index: int) -> None:
        env = self._envs[index]
        if env is not None:
            try:
                env.close()
            finally:
                self._envs[index] = None

    def _reset_one(self, index: int, kwargs: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        self._close_one(index)
        game_file = kwargs.get("game_file")
        if not game_file:
            raise ValueError("ALFWorld reset requires env_kwargs.game_file")
        with self._textworld_lock:
            env = _make_alfworld_env(game_file)
            self._envs[index] = env
            self._data_sources[index] = str(kwargs.get("data_source", "alfworld"))
            observation, raw_info = env.reset()
        task_description = extract_task(observation)
        history: List[str] = []
        prefix_len = int(kwargs.get("_tcod_prefix_len", 0))
        actions = list(kwargs.get("actions", []))
        done = False

        with self._textworld_lock:
            for step, action in enumerate(actions[:prefix_len], start=1):
                history.append(format_history(observation, step, action))
                observation, _, done, raw_info = env.step(action)
                if done:
                    break

        self._step_counts[index] = len(history)
        info = {
            "game_file": game_file,
            "data_source": self._data_sources[index],
            "task_description": task_description,
            "history": history,
            "expert_prefix_len": len(history),
            "replay_done": bool(done),
            "admissible_commands": self._commands(raw_info),
            "won": bool(done),
        }
        return observation, info

    def reset(self, kwargs: List[Dict[str, Any]]):
        if not kwargs or len(kwargs) > self.batch_size:
            raise ValueError(
                f"ALFWorld vector size is {self.batch_size}, got {len(kwargs)} reset records."
            )
        previous_active_count = self._active_count
        for index in range(len(kwargs), previous_active_count):
            self._close_one(index)
        futures = [
            self._loop.run_in_executor(self._executor, self._reset_one, index, item)
            for index, item in enumerate(kwargs)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*futures))
        self._active_count = len(kwargs)
        observations, infos = map(list, zip(*results))
        return observations, infos

    def _step_one(self, index: int, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        env = self._envs[index]
        if env is None:
            raise RuntimeError("ALFWorld step called before reset")
        try:
            with self._textworld_lock:
                observation, reward, done, raw_info = env.step(action)
        except Exception as exc:
            # A malformed command must not poison the whole Ray rollout.
            observation, reward, done, raw_info = "", 0.0, True, {"state_error": str(exc)}
        self._step_counts[index] += 1
        if self._step_counts[index] >= self.max_steps and not done:
            done = True
        info = {
            "data_source": self._data_sources[index],
            "admissible_commands": self._commands(raw_info),
            "won": bool(done and float(reward) > 0.0),
            "env_reward": float(reward),
            "state_error": raw_info.get("state_error"),
        }
        return observation, float(reward), bool(done), info

    def step(self, actions: List[str]):
        if len(actions) != self._active_count:
            raise ValueError(
                f"ALFWorld vector has {self._active_count} active games, got {len(actions)} actions."
            )
        futures = [
            self._loop.run_in_executor(self._executor, self._step_one, index, action)
            for index, action in enumerate(actions)
        ]
        results = self._loop.run_until_complete(asyncio.gather(*futures))
        observations, rewards, dones, infos = map(list, zip(*results))
        return observations, rewards, dones, infos

    def close(self) -> None:
        if self._closed:
            return
        for index in range(self.batch_size):
            self._close_one(index)
        self._executor.shutdown(wait=True)
        if not self._loop.is_closed():
            self._loop.close()
        self._closed = True

    def __del__(self):  # pragma: no cover - defensive cleanup only
        try:
            self.close()
        except Exception:
            pass


def build_alfworld_envs(seed: int = 0, env_num: int = 1, group_n: int = 1, is_train: bool = True, env_config=None):
    return AlfWorldVectorEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        is_train=is_train,
        env_config=env_config,
    )
