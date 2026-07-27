"""A dedicated frozen teacher scorer for native TCOD.

The worker consumes student token ids directly.  It never calls a tokenizer on
prompts/responses, which prevents a hidden re-tokenisation mismatch.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List


def tokenizer_fingerprint(tokenizer) -> str:
    vocabulary = tokenizer.get_vocab()
    payload = json.dumps(sorted(vocabulary.items()), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TeacherLogprobWorker:
    """Scores continuation token ids under a frozen Hugging Face teacher."""

    def __init__(self, config: Dict[str, Any], student_tokenizer_fingerprint: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if int(config.get("tensor_parallel_size", 1)) != 1:
            raise NotImplementedError(
                "TeacherLogprobWorker currently uses one dedicated GPU; set teacher.tensor_parallel_size=1."
            )
        self._torch = torch
        self.device = torch.device("cuda:0")
        self.score_micro_batch_size = int(config.get("score_micro_batch_size", 1))
        if self.score_micro_batch_size < 1:
            raise ValueError("teacher.score_micro_batch_size must be positive.")
        memory_fraction = float(config.get("gpu_memory_utilization", 0.90))
        if not 0.0 < memory_fraction <= 1.0:
            raise ValueError("teacher.gpu_memory_utilization must be in (0, 1].")
        torch.cuda.set_per_process_memory_fraction(memory_fraction, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            config["model_path"], trust_remote_code=bool(config.get("trust_remote_code", False))
        )
        if bool(config.get("strict_tokenizer_match", True)):
            teacher_fingerprint = tokenizer_fingerprint(self.tokenizer)
            if teacher_fingerprint != student_tokenizer_fingerprint:
                raise ValueError("TCOD teacher and student tokenizers differ; token-level distillation is unsafe.")
        dtype_name = str(config.get("dtype", "bfloat16"))
        dtype = getattr(torch, dtype_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            config["model_path"], torch_dtype=dtype, low_cpu_mem_usage=True,
            trust_remote_code=bool(config.get("trust_remote_code", False)),
        ).to(self.device).eval()
        self.pad_token_id = self.tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = self.tokenizer.eos_token_id

    def score(self, payload: Dict[str, Any]) -> List[List[float]]:
        """Return log-probs in the original padded response layout.

        ``sequences`` contain unpadded ``prompt + response`` ids.  Each output
        value at ``response_positions[i][j]`` scores exactly that generated
        student token, while all padding positions remain zero.
        """

        torch = self._torch
        sequences: List[List[int]] = payload["sequences"]
        prompt_lengths: List[int] = payload["prompt_lengths"]
        response_positions: List[List[int]] = payload["response_positions"]
        response_width = int(payload["response_width"])
        if not sequences:
            return []
        if any(len(sequence) <= prompt_length for sequence, prompt_length in zip(sequences, prompt_lengths)):
            raise ValueError("TCOD teacher received a trajectory without a response token.")
        result = [[0.0] * response_width for _ in sequences]
        for start in range(0, len(sequences), self.score_micro_batch_size):
            stop = min(start + self.score_micro_batch_size, len(sequences))
            chunk = sequences[start:stop]
            max_length = max(len(sequence) for sequence in chunk)
            input_ids = torch.full(
                (len(chunk), max_length), self.pad_token_id,
                dtype=torch.long, device=self.device,
            )
            attention_mask = torch.zeros_like(input_ids)
            for local_index, sequence in enumerate(chunk):
                if max(sequence) >= self.model.config.vocab_size:
                    raise ValueError("Student token id is outside the teacher vocabulary.")
                input_ids[local_index, : len(sequence)] = torch.tensor(
                    sequence, dtype=torch.long, device=self.device
                )
                attention_mask[local_index, : len(sequence)] = 1

            with torch.inference_mode():
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits[:, :-1, :]
                token_log_probs = torch.log_softmax(logits, dim=-1).gather(
                    -1, input_ids[:, 1:].unsqueeze(-1)
                ).squeeze(-1)

            for local_index, global_index in enumerate(range(start, stop)):
                prompt_length = prompt_lengths[global_index]
                positions = response_positions[global_index]
                expected = len(sequences[global_index]) - prompt_length
                if expected != len(positions):
                    raise ValueError("Teacher response length does not match the student response mask.")
                for offset, response_position in enumerate(positions):
                    # Token at sequence[prompt_length + offset] is predicted by
                    # logits at prompt_length + offset - 1.
                    result[global_index][response_position] = float(
                        token_log_probs[local_index, prompt_length + offset - 1].item()
                    )
            del logits, token_log_probs, input_ids, attention_mask
        return result
