from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from plot_eval_summary import plot_all_models_summary, plot_single_model_curves

SCENARIO_ORDER = {
    "rgb_clean": 0,
    "xzk_clean": 1,
    "rgb_whitebox": 2,
    "transfer_rgb_to_xzk": 3,
    "xzk_bpda_whitebox": 4,
}


def _atomic_write_text(path: Path, text: str):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def merge_model_dir(model_dir: Path) -> list[dict] | None:
    shard_files = sorted(model_dir.glob("eps_*/eval_results.json"))
    if not shard_files:
        return None

    merged: dict[tuple[str, str, float], dict] = {}
    for sf in shard_files:
        try:
            with open(sf, encoding="utf-8") as f:
                rows = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        for r in rows:
            eps_val = float(r["eps_255"])
            key = (str(r["scenario"]), str(r["attack"]), eps_val)
            merged[key] = {
                "scenario": str(r["scenario"]),
                "attack": str(r["attack"]),
                "eps_255": eps_val if eps_val % 1 else int(eps_val),
                "accuracy": float(r["accuracy"]),
            }

    if not merged:
        return None

    ordered = sorted(
        merged.values(),
        key=lambda r: (SCENARIO_ORDER.get(r["scenario"], 99), r["attack"], float(r["eps_255"])),
    )

    _atomic_write_text(model_dir / "eval_results.json", json.dumps(ordered, indent=2))

    csv_tmp = (model_dir / "eval_results.csv").with_suffix(f".{os.getpid()}.tmp")
    with open(csv_tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["scenario", "attack", "eps_255", "accuracy"])
        writer.writeheader()
        writer.writerows(ordered)
    os.replace(csv_tmp, model_dir / "eval_results.csv")

    png_tmp = (model_dir / "attack_curves.png").with_suffix(f".{os.getpid()}.tmp.png")
    plot_single_model_curves(ordered, png_tmp, model_name=model_dir.name)
    os.replace(png_tmp, model_dir / "attack_curves.png")

    eps_done = sorted({r["eps_255"] for r in ordered if float(r["eps_255"]) > 0})
    print(f"[merge] {model_dir.name}: {len(ordered)} rows (eps={eps_done}) -> {model_dir / 'eval_results.csv'}")
    return ordered


def main():
    parser = argparse.ArgumentParser(description="Merge per-epsilon eval shards and redraw summary plots")
    parser.add_argument("--results-root", type=Path, default=EXP_DIR / "results")
    args = parser.parse_args()

    if not args.results_root.exists():
        print(f"Results root not found: {args.results_root}")
        return

    any_merged = False
    for sub in sorted(args.results_root.iterdir()):
        if sub.is_dir():
            if merge_model_dir(sub) is not None:
                any_merged = True

    if any_merged:
        plot_all_models_summary(args.results_root)


if __name__ == "__main__":
    main()
