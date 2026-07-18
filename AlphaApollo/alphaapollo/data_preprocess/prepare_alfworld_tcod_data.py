"""Materialize local TCOD ALFWorld JSONL splits as AlphaApollo parquet data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


SPLITS = {
    "train_expert.jsonl": ("train", "alfworld_train"),
    "test.jsonl": ("seen", "alfworld_seen"),
    "test_unseen.jsonl": ("unseen", "alfworld_unseen"),
    "train_hard.jsonl": ("hard", "alfworld_hard"),
}


def convert_record(record: Dict, split: str, data_source: str, index: int) -> Dict:
    game_file = Path(record["game_file"])
    if not game_file.is_file():
        raise FileNotFoundError(f"ALFWorld game file is missing: {game_file}")
    actions = list(record.get("actions", []))
    env_kwargs = {
        "game_file": str(game_file),
        "actions": actions,
        "split": split,
        "data_source": data_source,
    }
    return {
        "data_source": data_source,
        "prompt": [{"role": "system", "content": "You are an ALFWorld agent."}],
        "ability": "alfworld",
        "reward_model": {"style": "rule", "ground_truth": ""},
        "extra_info": {"split": split, "index": index, **env_kwargs},
        "env_kwargs": env_kwargs,
    }


def convert_split(source: Path, split: str, data_source: str) -> List[Dict]:
    rows = []
    for index, line in enumerate(source.read_text(encoding="utf-8").splitlines()):
        if line.strip():
            rows.append(convert_record(json.loads(line), split, data_source, index))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("/data3/zlh/huchenhao/codes/taska/data/alfworld"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    validation_rows: List[Dict] = []
    for filename, (split, data_source) in SPLITS.items():
        rows = convert_split(args.source / filename, split, data_source)
        destination = args.output / f"{split}.parquet"
        pd.DataFrame.from_records(rows).to_parquet(destination, index=False)
        manifest[split] = {"path": str(destination), "count": len(rows)}
        if split != "train":
            validation_rows.extend(rows)
    validation_destination = args.output / "validation.parquet"
    pd.DataFrame.from_records(validation_rows).to_parquet(validation_destination, index=False)
    manifest["validation"] = {"path": str(validation_destination), "count": len(validation_rows)}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
