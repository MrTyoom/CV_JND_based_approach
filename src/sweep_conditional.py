"""Select a four-block noise profile on validation, then test the selected profile."""
import argparse
import csv
import hashlib
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

LEVELS = (0., .25, .5, .85, 1., 2.5)
ZERO = (0.,) * 4
PREVIOUS_WINNER = (.85, 0., .25, .5)
SEEDS = (42, 43, 44)
EPS = (2, 4, 8)


def candidate_profiles():
    return [p for p in itertools.product(LEVELS, repeat=4) if sum(p) < 8.5]


def rank(rows, drop):
    floor = rows[ZERO]["clean"] - drop
    eligible = [p for p in rows if rows[p]["clean"] >= floor]
    return sorted(eligible, key=lambda p: (-rows[p]["score"], -rows[p]["clean"], p))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def survivors(rows, drop, limit):
    selected = [p for p in rank(rows, drop) if p != ZERO]
    return [ZERO, *selected[:limit]]


def test_winners(root, out, winner, large):
    profiles = (ZERO, winner, PREVIOUS_WINNER) if large else (ZERO, winner)
    for seed in SEEDS:
        for profile in dict.fromkeys(profiles):
            label = "zero" if profile == ZERO else "selected" if profile == winner else "previous"
            for epsilon in EPS:
                path = out / "test_full" / f"{label}_{seed}_eps{epsilon}.csv"
                if path.exists() and path.with_suffix(".json").exists():
                    with path.open(newline="") as file:
                        row = next(csv.DictReader(file))
                    if all(abs(x-y) < 1e-6 for x, y in zip(profile, json.loads(row["profile"]))):
                        continue
                subprocess.run([sys.executable, str(Path(__file__).with_name("evaluate_comparison.py")),
                                "--model-dir", str(root / "conditional_axon" / f"seed_{seed}"),
                                "--baseline-dir", str(root / "baseline" / f"seed_{seed}"),
                                "--seed", str(seed), "--profile", *map(str, profile), "--noise-mode", "on",
                                "--full-test", "--epsilons", str(epsilon), "--output", str(path)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/comparison_v1"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--large", action="store_true", help="screen the complete grid on 512 validation images")
    parser.add_argument("--drop-pp", type=float, default=5.)
    parser.add_argument("--shortlist", type=int)
    parser.add_argument("--plan", action="store_true")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--selection-only", action="store_true", help="stop after writing winner.json")
    stages.add_argument("--test-only", action="store_true", help="test the saved winner on the full test split")
    args = parser.parse_args()
    if args.shortlist is None:
        args.shortlist = 24 if args.large else 3
    if not 0 <= args.drop_pp <= 100 or args.shortlist < 1:
        parser.error("invalid clean drop or shortlist size")
    profiles = list(itertools.product(LEVELS, repeat=4)) if args.large else candidate_profiles()
    screen_size, validation_size = (512, 512) if args.large else (128, 128)
    steps, eot = (20, 8) if args.large else (10, 4)
    offset = 256 if args.large else 0  # Hold out both subsets used by the earlier quick sweep.
    out = args.output or Path("results/profile_sweep_large" if args.large else "results/profile_sweep_1291_drop5")
    if args.test_only:
        winner = tuple(json.loads((out / "winner.json").read_text())["profile"])
        if args.plan:
            print(f"Full test: winner={winner}, zero" + (", previous winner" if args.large else "") + ", seeds 42/43/44, eps 2/4/8")
        else:
            test_winners(args.root, out, winner, args.large)
        return
    if args.plan:
        if args.large:
            print(f"{len(profiles)} on 512 images -> up to {args.shortlist} + zero + previous winner on 512; PGD20/EOT8, 3 seeds, eps 2/4/8")
        else:
            print(f"{len(profiles)} on 32 images -> up to 96 + zero on 128 -> up to {args.shortlist} + zero for PGD")
        return

    import torch
    from torch.utils.data import DataLoader, Subset
    from data import create_loaders
    from evaluate_comparison import ProfileModel, best_pgd, load_target
    from evaluate_conditional import averaged_logits, load_baseline, set_seed

    out.mkdir(parents=True, exist_ok=True)
    def model_dir(seed):
        return args.root / "conditional_axon" / f"seed_{seed}"

    baseline = args.root / "baseline"
    weights = [d / "model.pt" for seed in SEEDS for d in (model_dir(seed), baseline / f"seed_{seed}")]
    signature = dict(version=3, profiles=profiles, drop=args.drop_pp, shortlist=args.shortlist,
                     weights=[hashlib.sha256(p.read_bytes()).hexdigest() for p in weights])
    manifest = out / "protocol.json"
    if args.large:
        signature.update(version=4, screen_size=screen_size, validation_size=validation_size,
                         offset=offset, steps=steps, eot=eot, previous_winner=PREVIOUS_WINNER)
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(signature)):
        parser.error("protocol or weights changed, choose a different --output")
    save(manifest, signature)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, validation, _ = create_loaders(8, 0, 42)
    order = torch.randperm(len(validation.dataset), generator=torch.Generator().manual_seed(2027)).tolist()
    if len(order) < offset + screen_size + validation_size:
        raise ValueError("validation split too small for disjoint subsets")
    order = order[offset:]

    def batches(indices):
        return list(DataLoader(Subset(validation.dataset, indices), batch_size=8))

    def target(seed):
        model, _ = load_target(model_dir(seed), device)
        model.network.set_noise_in_eval(True)
        return model

    def correct(model, images, labels, profile, samples):
        with torch.no_grad():
            return (averaged_logits(model, images, profile, samples).argmax(1) == labels).sum().item()

    # Keep one atomic record per profile and seed so timed-out jobs can resume.
    def record(stage, seed, profile, calculate):
        folder = out / stage / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / ("_".join(map(str, profile)) + ".json")
        if not path.exists():
            set_seed(seed)
            tensor = torch.tensor(profile, device=device)
            save(path, calculate(tensor, 3 if any(profile) else 1))
        return json.loads(path.read_text())

    model = target(42)
    source = ProfileModel(load_baseline(baseline / "seed_42", device), False)
    screen_data = []
    set_seed(42)
    for images, labels in batches(order[:screen_size]):
        images, labels = images.to(device), labels.to(device)
        attacked = best_pgd(source, images, labels, None, 4/255, 10, 1, 1, 1)
        screen_data.append((images, attacked, labels))

    def screen(profile, samples, data):
        clean = transfer = 0
        total = 0
        for images, attacked, labels in data:
            total += labels.numel()
            clean += correct(model, images, labels, profile, samples)
            transfer += correct(model, attacked, labels, profile, samples)
        return dict(clean=100*clean/total, score=100*transfer/total)

    def run_stage(stage, candidates, calculate):
        started = time.monotonic()
        rows = {}
        for index, p in enumerate(candidates, 1):
            rows[p] = record(stage, 42, p, calculate)
            if index % 25 == 0 or index == len(candidates):
                print(f"{stage} {index}/{len(candidates)}, elapsed {time.monotonic()-started:.0f}s", flush=True)
        return rows

    coarse = {}
    retained = profiles
    if not args.large:
        coarse = run_stage("coarse", profiles, lambda p, _: screen(p, 1, screen_data[:4]))
        retained = survivors(coarse, args.drop_pp + 5, 96)
    screening = run_stage("screen", retained, lambda p, samples: screen(p, samples, screen_data))
    finalists = survivors(screening, args.drop_pp, args.shortlist)
    if args.large and PREVIOUS_WINNER not in finalists:
        finalists.append(PREVIOUS_WINNER)
    pending = out / "screening.tmp"
    with pending.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["V1", "V2", "V4", "IT", "clean_32", "transfer_4_32", f"clean_{screen_size}", f"transfer_4_{screen_size}", "finalist"])
        for p in profiles:
            early = coarse.get(p, {})
            later = screening.get(p, {})
            writer.writerow([*p, early.get("clean"), early.get("score"), later.get("clean"), later.get("score"), p in finalists])
    pending.replace(out / "screening.csv")
    del screen_data, source, model
    validation_data = batches(order[screen_size:screen_size + validation_size])
    scores = {p: [] for p in finalists}
    for seed in SEEDS:
        model = target(seed)
        for epsilon in EPS:
            def evaluate(profile, samples):
                clean = robust = 0
                for images, labels in validation_data:
                    images, labels = images.to(device), labels.to(device)
                    clean += correct(model, images, labels, profile, samples)
                    attacked = best_pgd(model, images, labels, profile, epsilon/255,
                                        steps, eot if samples > 1 else 1, samples, 1)
                    robust += correct(model, attacked, labels, profile, samples)
                return dict(clean=100*clean/validation_size, robust=100*robust/validation_size)

            for p in finalists:
                row = record(f"validation_eps{epsilon}", seed, p, evaluate)
                scores[p].append((epsilon, row))
                print(f"Validation seed={seed} epsilon={epsilon} profile={p}", flush=True)
    summary = {}
    for p, measurements in scores.items():
        row = {f"pgd_{e}": mean(r["robust"] for eps, r in measurements if eps == e) for e in EPS}
        summary[p] = dict(score=mean(row.values()), clean=mean(r["clean"] for _, r in measurements), **row)
    winner = rank(summary, args.drop_pp)[0]
    table = out / "validation.csv"
    pending = table.with_suffix(".tmp")
    with pending.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["profile", "drop_pp", "pareto", *summary[ZERO]])
        writer.writeheader()
        for p, row in summary.items():
            # A profile is dominated when another matches both metrics and improves one.
            pareto = not any(other["clean"] >= row["clean"] and other["score"] >= row["score"]
                             and (other["clean"], other["score"]) != (row["clean"], row["score"])
                             for other in summary.values())
            writer.writerow(dict(profile=json.dumps(p), drop_pp=summary[ZERO]["clean"]-row["clean"],
                                 pareto=pareto, **row))
    pending.replace(table)
    save(out / "winner.json", dict(profile=winner, **summary[winner]))
    print(f"Selected {winner}: {summary[winner]}", flush=True)
    if args.selection_only:
        return
    test_winners(args.root, out, winner, args.large)


if __name__ == "__main__":
    main()
