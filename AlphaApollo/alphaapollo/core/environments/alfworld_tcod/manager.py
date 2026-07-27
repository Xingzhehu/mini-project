"""AlphaApollo EnvironmentManager adapter for paper-faithful ALFWorld TCOD."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from alphaapollo.core.environments.base import EnvironmentManagerBase, to_numpy

from .prompts import (
    ALFWORLD_TEMPLATE,
    ALFWORLD_TEMPLATE_NO_HIS,
    HISTORY_LENGTH,
    format_admissible_commands,
    format_history,
    format_observation,
    parse_action,
)


class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    """Turns raw TextWorld state into the released TCOD multi-turn prompt."""

    def __init__(self, envs, config):
        super().__init__(envs=envs, projection_f=None, config=config)
        self._observations: List[str] = []
        self._infos: List[Dict[str, Any]] = []
        self._histories: List[List[str]] = []
        self._task_descriptions: List[str] = []
        # TCOD's released workflow keeps two complementary histories:
        # ``_histories`` is the two-entry, environment-state summary embedded in
        # the current user prompt, while ``_memories`` is the complete sequence
        # of prior user prompts and student responses passed to the chat
        # template.  Expert actions replayed for B2F belong only to the former,
        # matching the released checkpoint workflow.
        self._memories: List[List[Dict[str, str]]] = []
        self._current_prompts: List[str] = []

    def reset(self, kwargs: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        observations, infos = self.envs.reset(kwargs=kwargs)
        self._observations = list(observations)
        self._infos = list(infos)
        self._histories = [list(info["history"]) for info in infos]
        self._task_descriptions = [info["task_description"] for info in infos]
        self._memories = [[] for _ in infos]
        return self._build_observations(init=True), infos

    def _build_prompt(self, index: int) -> str:
        history = self._histories[index]
        observation = format_observation(self._observations[index])
        admissible_actions = format_admissible_commands(
            self._infos[index].get("admissible_commands", [])
        )
        if len(history) < HISTORY_LENGTH:
            return ALFWORLD_TEMPLATE_NO_HIS.format(
                current_observation=observation,
                admissible_actions=admissible_actions,
            )
        return ALFWORLD_TEMPLATE.format(
            task_description=self._task_descriptions[index],
            step_count=len(history),
            history_length=min(HISTORY_LENGTH, len(history)),
            action_history="\n".join(history[-HISTORY_LENGTH:]),
            current_step=len(history) + 1,
            current_observation=observation,
            admissible_actions=admissible_actions,
        )

    def _build_observations(self, init: bool = False) -> Dict[str, Any]:
        self._current_prompts = [
            self._build_prompt(index) for index in range(len(self._observations))
        ]
        return {
            "text": list(self._current_prompts),
            # Do not mutate ``_memories`` here: the user prompt becomes part of
            # persistent context only after the model has actually generated a
            # response for it.  This is the same append order as Trinity TCOD.
            "messages": [
                [*self._memories[index], {"role": "user", "content": prompt}]
                for index, prompt in enumerate(self._current_prompts)
            ],
            "image": None,
            "anchor": list(self._observations),
        }

    def step(self, text_actions: List[str]):
        if len(text_actions) != len(self._current_prompts):
            raise ValueError(
                "ALFWorld received an action batch that does not match its current prompts."
            )
        actions: List[str] = []
        valids: List[bool] = []
        admissible: List[bool] = []
        previous_observations = list(self._observations)
        previous_steps = [len(history) for history in self._histories]
        for index, text_action in enumerate(text_actions):
            action, valid = parse_action(text_action)
            actions.append(action)
            valids.append(valid)
            commands = self._infos[index].get("admissible_commands", [])
            admissible.append(bool(valid and action in commands))
            # Keep the unmodified student response, including its reasoning,
            # because the next TCOD turn conditions on the complete chat
            # history.  The environment itself only receives the parsed action.
            self._memories[index].extend(
                [
                    {"role": "user", "content": self._current_prompts[index]},
                    {"role": "assistant", "content": text_action},
                ]
            )

        observations, rewards, dones, infos = self.envs.step(actions)
        self._observations = list(observations)
        self._infos = list(infos)
        for index, action in enumerate(actions):
            self._histories[index].append(
                format_history(previous_observations[index], previous_steps[index] + 1, action)
            )
            infos[index]["is_action_valid"] = to_numpy(valids[index])
            infos[index]["is_action_admissible"] = to_numpy(admissible[index])

        return self._build_observations(), to_numpy(rewards), to_numpy(dones), infos

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        for step in reversed(range(len(total_batch_list[batch_idx]))):
            if total_batch_list[batch_idx][step]["active_masks"]:
                info = total_infos[batch_idx][step]
                won = float(info["won"])
                success["success_rate"].append(won)
                data_source = str(info.get("data_source", "alfworld"))
                success[f"{data_source}_success_rate"].append(won)
                return
