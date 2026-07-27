"""CPU-only contract tests for the native AlphaApollo TCOD implementation."""

from __future__ import annotations

from pathlib import Path

import pytest
torch = pytest.importorskip("torch", reason="native TCOD trainer tests require the AlphaApollo torch runtime")
from omegaconf import OmegaConf

from alphaapollo.core.environments.alfworld_tcod.prompts import (
    ALFWORLD_TEMPLATE_NO_HIS,
    parse_action,
)
from alphaapollo.core.generation.multi_turn_rollout.rollout_loop import TCODCurriculumScheduler
from alphaapollo.data_preprocess.prepare_alfworld_tcod_data import convert_record
from verl.trainer.ppo.ray_trainer import compute_tcod_advantage_from_log_probs
from verl.workers.teacher_logprob_worker import tokenizer_fingerprint


def _config(variant: str):
    return OmegaConf.create(
        {
            "algorithm": {
                "adv_estimator": "tcod",
                "tcod": {"variant": variant, "k_start": 1, "growth_interval": 6},
            },
            "env": {"max_steps": 30},
        }
    )


def test_released_prompt_parser_requires_action_tag():
    assert "<action> </action>" in ALFWORLD_TEMPLATE_NO_HIS
    assert parse_action("<think>x</think><action>go to fridge 1</action>") == ("go to fridge 1", True)
    assert parse_action("$action go to fridge 1") == ("", False)


def test_f2b_and_b2f_temporal_schedule_boundaries():
    f2b = TCODCurriculumScheduler(_config("f2b"))
    assert f2b.depth(0, True) == 1
    assert f2b.depth(6, True) == 2
    assert f2b.depth(999, True) == 30
    f2b_kwargs, k = f2b.prepare_reset_kwargs([{"actions": ["a"] * 8}], 12, True)
    assert (k, f2b_kwargs[0]["_tcod_prefix_len"]) == (3, 0)
    assert f2b.student_turn_limit(12, True) == 3

    b2f = TCODCurriculumScheduler(_config("b2f"))
    b2f_kwargs, k = b2f.prepare_reset_kwargs([{"actions": ["a"] * 8}], 12, True)
    assert (k, b2f_kwargs[0]["_tcod_prefix_len"]) == (3, 5)
    assert b2f.student_turn_limit(12, True) == 30
    validation_kwargs, validation_k = b2f.prepare_reset_kwargs([{"actions": ["a"] * 8}], 12, False)
    assert validation_k == 30
    assert validation_kwargs[0]["_tcod_prefix_len"] == 0


def test_preprocessor_preserves_expert_actions_and_checks_game_file(tmp_path: Path):
    game_file = tmp_path / "game.tw-pddl"
    game_file.touch()
    row = convert_record(
        {"game_file": str(game_file), "actions": ["go to fridge 1", "open fridge 1"]},
        split="train",
        data_source="alfworld_train",
        index=4,
    )
    assert row["env_kwargs"]["actions"] == ["go to fridge 1", "open fridge 1"]
    assert row["env_kwargs"]["game_file"] == str(game_file)
    assert row["extra_info"]["split"] == "train"


def test_tcod_advantage_masks_padding_and_has_identity_returns():
    teacher = torch.tensor([[-1.0, -2.0, -3.0]])
    student = torch.tensor([[-2.0, -1.0, -9.0]])
    mask = torch.tensor([[1, 1, 0]])
    advantages, returns = compute_tcod_advantage_from_log_probs(teacher, student, mask, 0.5)
    assert torch.equal(advantages, torch.tensor([[0.5, -0.5, 0.0]]))
    assert torch.equal(advantages, returns)


def test_tokenizer_fingerprint_is_stable_for_identical_vocabularies():
    class FakeTokenizer:
        def __init__(self, vocab):
            self._vocab = vocab

        def get_vocab(self):
            return self._vocab

    assert tokenizer_fingerprint(FakeTokenizer({"a": 1, "b": 2})) == tokenizer_fingerprint(
        FakeTokenizer({"b": 2, "a": 1})
    )
