"""One-game, no-model smoke test for ALFWorld state reset and B2F replay."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from alphaapollo.core.environments.alfworld_tcod.envs import AlfWorldVectorEnv
from alphaapollo.core.environments.alfworld_tcod.manager import AlfWorldEnvironmentManager


DATA = Path("/data3/zlh/huchenhao/codes/taska/data/alfworld/train_expert.jsonl")


def main() -> None:
    record = json.loads(DATA.read_text(encoding="utf-8").splitlines()[0])
    config = SimpleNamespace(env=SimpleNamespace(max_steps=30))
    vector_env = AlfWorldVectorEnv(env_num=1, group_n=1, is_train=True, env_config=config.env)
    env = AlfWorldEnvironmentManager(vector_env, config)
    try:
        observations, infos = env.reset(
            [{"game_file": record["game_file"], "actions": record["actions"], "_tcod_prefix_len": 2, "data_source": "smoke"}]
        )
        assert infos[0]["expert_prefix_len"] == 2
        assert len(infos[0]["history"]) == 2
        assert "Your task is to:" in observations["text"][0]
        response = f"<think>follow expert</think><action>{record['actions'][2]}</action>"
        next_observations, _, _, step_infos = env.step([response])
        assert step_infos[0]["data_source"] == "smoke"
        assert "won" in step_infos[0]
        assert [message["role"] for message in next_observations["messages"][0]] == ["user", "assistant", "user"]
        assert next_observations["messages"][0][1]["content"] == response
    finally:
        env.close()


if __name__ == "__main__":
    main()
