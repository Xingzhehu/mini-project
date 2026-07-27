"""No-pytest CPU contract checks for the native TCOD integration."""

from __future__ import annotations

import unittest
from pathlib import Path

import torch
from omegaconf import OmegaConf

from alphaapollo.core.environments.alfworld_tcod.prompts import parse_action
from alphaapollo.core.environments.alfworld_tcod.manager import AlfWorldEnvironmentManager
from alphaapollo.core.generation.multi_turn_rollout.rollout_loop import TCODCurriculumScheduler
from alphaapollo.data_preprocess.prepare_alfworld_tcod_data import convert_record
from alphaapollo.workflows.api import load_config
from verl.trainer.ppo.ray_trainer import compute_tcod_advantage_from_log_probs


class TCODCPUContractTest(unittest.TestCase):
    def test_prompt_parser(self):
        self.assertEqual(parse_action("<action>open fridge 1</action>"), ("open fridge 1", True))
        self.assertEqual(parse_action("$action open fridge 1"), ("", False))
        self.assertEqual(parse_action("<action>open fridge 1"), ("", False))

    def test_curriculum_boundaries(self):
        cfg = OmegaConf.create(
            {"algorithm": {"adv_estimator": "tcod", "tcod": {"variant": "b2f", "k_start": 1, "growth_interval": 6}}, "env": {"max_steps": 30}}
        )
        scheduler = TCODCurriculumScheduler(cfg)
        self.assertEqual(scheduler.depth(0, True), 1)
        self.assertEqual(scheduler.depth(6, True), 2)
        rows, depth = scheduler.prepare_reset_kwargs([{"actions": ["a"] * 8}], 12, True)
        self.assertEqual((depth, rows[0]["_tcod_prefix_len"]), (3, 5))
        self.assertEqual(scheduler.student_turn_limit(12, True), 30)
        self.assertEqual(scheduler.student_turn_limit(12, False), 30)

    def test_f2b_turn_limit_and_full_chat_memory(self):
        cfg = OmegaConf.create(
            {"algorithm": {"adv_estimator": "tcod", "tcod": {"variant": "f2b", "k_start": 1, "growth_interval": 6}}, "env": {"max_steps": 30}}
        )
        self.assertEqual(TCODCurriculumScheduler(cfg).student_turn_limit(12, True), 3)

        class FakeVectorEnv:
            def reset(self, kwargs):
                return ["initial observation"], [{
                    "history": [],
                    "task_description": "put the object away",
                    "admissible_commands": ["look"],
                }]

            def step(self, actions):
                self.actions = actions
                return ["next observation"], [0.0], [False], [{
                    "admissible_commands": ["look"],
                    "won": False,
                }]

        env = AlfWorldEnvironmentManager(FakeVectorEnv(), type("Config", (), {"env": cfg.env})())
        observations, _ = env.reset([{}])
        self.assertEqual(observations["messages"][0], [{"role": "user", "content": observations["text"][0]}])
        next_observations, _, _, _ = env.step(["<think>inspect</think><action>look</action>"])
        memory = next_observations["messages"][0]
        self.assertEqual([message["role"] for message in memory], ["user", "assistant", "user"])
        self.assertEqual(memory[1]["content"], "<think>inspect</think><action>look</action>")

    def test_data_and_advantage_contract(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tempdir:
            game = Path(tempdir) / "game.tw-pddl"
            game.touch()
            row = convert_record({"game_file": str(game), "actions": ["a", "b"]}, "train", "alfworld_train", 0)
            self.assertEqual(row["env_kwargs"]["actions"], ["a", "b"])
        advantages, returns = compute_tcod_advantage_from_log_probs(
            torch.tensor([[-1.0, -2.0]]), torch.tensor([[-2.0, -1.0]]), torch.tensor([[1, 0]]), 0.5
        )
        self.assertTrue(torch.equal(advantages, torch.tensor([[0.5, 0.0]])))
        self.assertTrue(torch.equal(advantages, returns))

    def test_native_workflow_config(self):
        config = load_config("examples/configs/tcod_alfworld.yaml")
        self.assertEqual(config["runner"]["module"], "alphaapollo.core.generation.verl.trainer.main_ppo")
        self.assertEqual(config["preprocess"][0]["module"], "alphaapollo.data_preprocess.prepare_alfworld_tcod_data")
        self.assertIn("algorithm.adv_estimator=tcod", config["runner"]["overrides"])
        self.assertIn("actor_rollout_ref.rollout.multi_turn.enable=false", config["runner"]["overrides"])
        self.assertIn("trainer.logger=['tensorboard']", config["runner"]["overrides"])
        self.assertIn("TENSORBOARD_DIR", config["env"])


if __name__ == "__main__":
    unittest.main()
