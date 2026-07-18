"""ALFWorld evaluator matching TCOD's released OPD/TCOD prompt workflow.

The training workflows in ``TCOD/.../envs/TCOD/alfworld`` require an
auxiliary teacher to compute distillation log-probabilities. This evaluator
uses the same environment construction, two-step history, prompt templates,
and action parser without requiring an auxiliary model.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import List, Optional

from trinity.common.experience import Experience
from trinity.common.models.model import ModelWrapper
from trinity.common.workflows.workflow import MultiTurnWorkflow, Task
from trinity.common.workflows.envs.TCOD.alfworld.utils import (
    ALFWORLD_TEMPLATE,
    ALFWORLD_TEMPLATE_NO_HIS,
    HISTORY_LENGTH,
    _create_alfworld_env,
    _extract_task,
    _format_history,
    format_observation,
    parse_action,
)


class PaperAlfworldEvalWorkflow(MultiTurnWorkflow):
    """Benchmark workflow using TCOD Appendix E's ALFWorld prompt protocol."""

    is_async = True
    can_repeat = False

    def __init__(
        self,
        *,
        task: Task,
        model: ModelWrapper,
        auxiliary_models: Optional[List[ModelWrapper]] = None,
    ):
        super().__init__(task=task, model=model, auxiliary_models=auxiliary_models)
        self.task_desc = task.task_desc or "0"
        self.max_env_steps = task.workflow_args.get("max_env_steps", 30)

    async def run_async(self) -> List[Experience]:
        env = _create_alfworld_env(self.task_desc)
        try:
            observation, info = env.reset()
            task_description = _extract_task(observation)
            history: list[str] = []
            messages: list[dict[str, str]] = []
            success = False
            rounds = self.max_env_steps
            generation_args = asdict(self.task.rollout_args)
            generation_args["n"] = 1

            for step in range(self.max_env_steps):
                formatted_observation = format_observation(observation)
                admissible_actions = info.get("admissible_commands", [])
                if admissible_actions and isinstance(admissible_actions[0], list):
                    admissible_actions = admissible_actions[0]
                rendered_actions = "\n ".join(
                    f"'{action}'" for action in admissible_actions if action != "help"
                )
                if len(history) < HISTORY_LENGTH:
                    prompt = ALFWORLD_TEMPLATE_NO_HIS.format(
                        current_observation=formatted_observation,
                        admissible_actions=rendered_actions,
                    )
                else:
                    prompt = ALFWORLD_TEMPLATE.format(
                        task_description=task_description,
                        step_count=step,
                        history_length=min(HISTORY_LENGTH, len(history)),
                        action_history="\n".join(history[-HISTORY_LENGTH:]),
                        current_step=step + 1,
                        current_observation=formatted_observation,
                        admissible_actions=rendered_actions,
                    )

                messages.append({"role": "user", "content": prompt})
                response = (await self.model.chat_async(messages, **generation_args))[0]
                response_text = response.response_text or ""
                messages.append({"role": "assistant", "content": response_text})
                action = parse_action(response_text)
                history.append(_format_history(formatted_observation, step + 1, action))
                observation, reward, done, info = env.step(action)
                if done:
                    success = reward > 0
                    rounds = step + 1
                    break

            experience = await self.process_messages_to_experience_async(
                messages,
                float(success),
                {
                    "env_rounds": rounds,
                    "env_done": float(success),
                    "success": float(success),
                },
            )
            return [experience]
        finally:
            env.close()
