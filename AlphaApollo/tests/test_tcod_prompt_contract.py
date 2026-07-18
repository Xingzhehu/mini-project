import importlib.util
from pathlib import Path


PROMPTS_PATH = Path(__file__).parents[1] / "alphaapollo" / "core" / "environments" / "alfworld_tcod" / "prompts.py"
SPEC = importlib.util.spec_from_file_location("tcod_alfworld_prompts", PROMPTS_PATH)
prompts = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(prompts)


def test_tcod_prompt_contract_and_strict_action_parser():
    assert prompts.HISTORY_LENGTH == 2
    assert "<think> </think>" in prompts.ALFWORLD_TEMPLATE_NO_HIS
    assert "<action> </action>" in prompts.ALFWORLD_TEMPLATE
    assert prompts.parse_action("<think>plan</think><action>open fridge 1</action>") == ("open fridge 1", True)
    assert prompts.parse_action("<action>open fridge 1") == ("", False)
    assert prompts.parse_action("$action open fridge 1") == ("", False)
