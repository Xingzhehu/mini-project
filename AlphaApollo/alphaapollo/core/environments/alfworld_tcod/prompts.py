"""Paper-compatible ALFWorld prompts and action parsing for TCOD.

Keep this module independent from the legacy Trinity implementation.  The text
of the two prompts and the two-entry history protocol intentionally matches
``TCOD/.../alfworld/utils.py`` so native AlphaApollo rollouts see the same
state representation as the released experiment.
"""

from __future__ import annotations

from typing import Tuple


ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

HISTORY_LENGTH = 2
MEMORY_FORMAT = "[Observation {step_num}: '{obs}', Action {step_num}: '{act}']"


def parse_action(response: str) -> Tuple[str, bool]:
    """Extract the released TCOD ``<action>...</action>`` action format.

    There is deliberately no fallback for ``$action`` or free-form commands.
    As in the released implementation, malformed text becomes the empty
    command and is still handed to TextWorld; this lets the benchmark expose
    the consequence instead of silently repairing the policy output.
    """

    try:
        if "<action>" not in response or "</action>" not in response:
            return "", False
        action = response.split("<action>", 1)[1].split("</action>", 1)[0].strip()
    except (AttributeError, IndexError):
        return "", False
    return action, bool(action)


def format_observation(observation: str) -> str:
    return observation.strip()


def extract_task(observation: str) -> str:
    marker = "Your task is to: "
    start = observation.find(marker)
    if start == -1:
        raise ValueError("Task description not found in ALFWorld observation.")
    return observation[start + len(marker) :].strip()


def format_history(observation: str, step_num: int, action: str) -> str:
    return MEMORY_FORMAT.format(step_num=step_num, obs=format_observation(observation), act=action)


def format_admissible_commands(commands) -> str:
    if commands and isinstance(commands[0], list):
        commands = commands[0]
    return "\n ".join(f"'{command}'" for command in (commands or []) if command != "help")
