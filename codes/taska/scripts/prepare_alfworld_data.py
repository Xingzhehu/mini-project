#!/usr/bin/env python3
"""Materialize TCOD's official ALFWorld splits with local game-file paths.

TCOD's released ``train_expert.jsonl`` contains the hand-coded expert actions
needed by B2F/F2B checkpoints, but its paths point at the authors' /nas mount.
This utility copies those immutable split definitions and rewrites only the
``game_file`` field to an ALFWorld installation supplied by the caller.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SPLITS = ("train.jsonl", "train_expert.jsonl", "train_hard.jsonl", "test.jsonl", "test_unseen.jsonl")


def local_game_path(raw_path: str, alfworld_root: Path) -> Path:
    marker = "/json_2.1.1/"
    if marker not in raw_path:
        raise ValueError(f"Unexpected ALFWorld game path: {raw_path}")
    return alfworld_root / "json_2.1.1" / raw_path.split(marker, 1)[1]


def rewrite_split(source: Path, destination: Path, alfworld_root: Path) -> int:
    records = []
    missing = []
    for line in source.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        game_path = local_game_path(record["game_file"], alfworld_root)
        if not game_path.is_file():
            missing.append(str(game_path))
        record["game_file"] = str(game_path)
        records.append(record)
    if missing:
        preview = "\n  ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} game files referenced by {source.name} are absent.\n  {preview}"
        )
    destination.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="TCOD_examples/alfworld/alfworld_data")
    parser.add_argument("--alfworld-root", type=Path, required=True, help="Directory containing json_2.1.1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not (args.alfworld_root / "json_2.1.1").is_dir():
        raise FileNotFoundError(f"Missing {args.alfworld_root}/json_2.1.1; run alfworld-download first.")
    args.output.mkdir(parents=True, exist_ok=True)
    counts = {name: rewrite_split(args.source / name, args.output / name, args.alfworld_root) for name in SPLITS}
    (args.output / "manifest.json").write_text(
        json.dumps({"alfworld_root": str(args.alfworld_root.resolve()), "counts": counts}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
