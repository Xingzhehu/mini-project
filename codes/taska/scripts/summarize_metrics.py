#!/usr/bin/env python3
"""Export TCOD TensorBoard metrics without mixing benchmark and train monitoring.

The paper-facing table contains only the teacher baseline and each student's
post-training *full* ALFWorld benchmark (seen/unseen/hard).  The 10-task seen
evaluation performed periodically during training is retained separately as a
training diagnostic and is never used as a final success rate.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


METHODS = ("opd", "tcod_b2f", "tcod_f2b")
BENCHMARK_RUNS = ("teacher_pretrain_eval",) + tuple(
    f"{method}_posttrain_eval" for method in METHODS
)


def run_name_for(path: Path) -> str:
    """Return TCOD's run/checkpoint name embedded in an event-file path."""
    parts = path.parts
    try:
        return parts[parts.index("ALFWORLD_TCOD_QWEN3") + 1]
    except (ValueError, IndexError):
        return "unknown"


def method_for(run_name: str) -> str | None:
    if run_name == "teacher_pretrain_eval":
        return "teacher_pretrain_eval"
    for method in METHODS:
        if run_name == method or run_name == f"{method}_posttrain_eval":
            return method
    return None


def split_for(tag: str) -> str | None:
    """Classify an ALFWorld split; unseen must be checked before seen."""
    name = tag.lower()
    if "unseen" in name:
        return "unseen"
    if "hard" in name:
        return "hard"
    if "seen" in name:
        return "seen"
    return None


def load_scalars(root: Path):
    rows = []
    for event_file in root.rglob("events.out.tfevents.*"):
        run_name = run_name_for(event_file)
        method = method_for(run_name)
        if method is None:
            continue
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        try:
            accumulator.Reload()
        except Exception as exc:
            print(f"Skipping unreadable event file {event_file}: {exc}")
            continue
        role = event_file.parent.name
        for tag in accumulator.Tags().get("scalars", []):
            for scalar in accumulator.Scalars(tag):
                rows.append(
                    (method, run_name, role, tag, scalar.step, scalar.wall_time, scalar.value)
                )
    return rows


def choose_tag(tags: set[str], kind: str) -> str | None:
    if kind == "kl":
        preferred = ("kl/trajectory_mean", "kl/mean", "kl_divergence")
        candidates = [tag for tag in tags if "kl" in tag.lower()]
    else:
        preferred = ("success",)
        candidates = [tag for tag in tags if "success" in tag.lower()]
    for needle in preferred:
        exact = [tag for tag in candidates if tag.endswith(needle)]
        if exact:
            return sorted(exact, key=len)[0]
    return sorted(candidates, key=len)[0] if candidates else None


def stability(values: list[float]) -> tuple[str, str, str]:
    if len(values) < 2:
        return ("n/a", "n/a", "n/a")
    tail = values[max(0, math.floor(len(values) * 0.8)) :]
    tail_mean = sum(tail) / len(tail)
    tail_std = (sum((value - tail_mean) ** 2 for value in tail) / len(tail)) ** 0.5
    jumps = [abs(right - left) for left, right in zip(values, values[1:])]
    return (f"{tail_std:.6g}", f"{sum(jumps) / len(jumps):.6g}", f"{max(jumps):.6g}")


def convergence_step(series: list[tuple[int, float]]) -> str:
    if len(series) < 10:
        return "n/a"
    width = max(5, len(series) // 10)
    final = [value for _, value in series[-width:]]
    final_mean = sum(final) / len(final)
    final_std = (sum((value - final_mean) ** 2 for value in final) / len(final)) ** 0.5
    tolerance = max(final_std * 2, abs(final_mean) * 0.1, 1e-8)
    for index in range(width - 1, len(series) - width + 1):
        window = [value for _, value in series[index - width + 1 : index + 1]]
        if abs(sum(window) / width - final_mean) <= tolerance:
            return str(series[index][0])
    return "not reached"


def final_success(tags: dict[str, list[tuple[int, float]]], split: str) -> tuple[str, str]:
    candidates = [
        tag
        for tag in tags
        if "success" in tag.lower() and split_for(tag) == split
    ]
    if not candidates:
        return ("n/a", "")
    tag = choose_tag(set(candidates), "success")
    assert tag is not None
    return (f"{sorted(tags[tag])[-1][1]:.4f}", tag)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="OUTPUT_ROOT")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load_scalars(args.root)

    with (args.output / "all_scalars.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("method", "run_name", "role", "tag", "step", "wall_time", "value"))
        writer.writerows(rows)

    grouped: dict[str, dict[str, list[tuple[int, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for _method, run_name, _role, tag, step, _time, value in rows:
        grouped[run_name][tag].append((step, value))

    # Strict paper-facing benchmark table: no periodic train monitoring tags.
    benchmark_rows = []
    report = [
        "# ALFWorld TCOD metrics",
        "",
        "## Full benchmark success rate",
        "",
        "Only the teacher baseline and the complete post-training seen/unseen/hard "
        "evaluations appear below. Training-time 10-task seen monitoring is excluded.",
        "",
        "| Model | Seen | Unseen | Hard |",
        "|---|---:|---:|---:|",
    ]
    labels = {"teacher_pretrain_eval": "teacher (pre-train)"}
    labels.update({f"{method}_posttrain_eval": f"student ({method})" for method in METHODS})
    for run_name in BENCHMARK_RUNS:
        tags = grouped.get(run_name, {})
        values = []
        tag_names = []
        for split in ("seen", "unseen", "hard"):
            value, tag = final_success(tags, split)
            values.append(value)
            tag_names.append(tag)
            benchmark_rows.append((run_name, split, value, tag))
        report.append(f"| {labels[run_name]} | {values[0]} | {values[1]} | {values[2]} |")

    with (args.output / "full_benchmark_success.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(("run_name", "split", "success_rate", "tensorboard_tag"))
        writer.writerows(benchmark_rows)

    report.extend(
        [
            "",
            "## Training stability and convergence",
            "",
            "| Method | KL tag | KL final | Tail std | Mean |ΔKL| | Max |ΔKL| | Stable-by step |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    plt.figure(figsize=(10, 5))
    plotted = False
    for method in METHODS:
        tags = grouped.get(method, {})  # exact train run only, never post-train benchmark
        kl_tag = choose_tag(set(tags), "kl")
        if kl_tag:
            series = sorted(tags[kl_tag])
            steps, values = zip(*series)
            tail_std, mean_jump, max_jump = stability(list(values))
            report.append(
                f"| {method} | `{kl_tag}` | {values[-1]:.6g} | {tail_std} | "
                f"{mean_jump} | {max_jump} | {convergence_step(series)} |"
            )
            plt.plot(steps, values, label=method)
            plotted = True
        else:
            report.append(f"| {method} | n/a | n/a | n/a | n/a | n/a | n/a |")

    report.extend(
        [
            "",
            "## Training-time monitoring (not a final benchmark)",
            "",
            "These values, when logged, are from the official 10-task seen subset used "
            "during training and are intentionally separate from the full benchmark table.",
            "",
            "| Method | Final monitored seen success | TensorBoard tag |",
            "|---|---:|---|",
        ]
    )
    for method in METHODS:
        tags = grouped.get(method, {})
        candidates = [
            tag
            for tag in tags
            if "success" in tag.lower() and "during_train" in tag.lower()
        ]
        tag = choose_tag(set(candidates), "success") if candidates else None
        value = f"{sorted(tags[tag])[-1][1]:.4f}" if tag else "n/a"
        report.append(f"| {method} | {value} | `{tag}` |" if tag else f"| {method} | n/a | n/a |")

    if plotted:
        plt.xlabel("training step")
        plt.ylabel("trajectory KL estimate")
        plt.title("TCOD / OPD KL divergence (training only)")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(args.output / "kl_divergence.png", dpi=180)
    else:
        report.append("\nNo KL scalars are available yet; training has not reached a logged update.")
    (args.output / "metrics_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(args.output / "metrics_report.md")


if __name__ == "__main__":
    main()
