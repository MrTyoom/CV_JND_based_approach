"""Full-test FGSM and BIM for the profile selected on validation."""
import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data import create_loaders
from evaluate_comparison import ProfileModel, load_target
from evaluate_conditional import averaged_logits, eot_fgsm, load_baseline, set_seed


def attack(name, model, images, labels, profile, epsilon, samples):
    if name == "fgsm":
        return eot_fgsm(model, images, labels, profile, epsilon, samples)
    candidate = images
    for _ in range(10):
        candidate = eot_fgsm(model, candidate, labels, profile, epsilon / 4, samples)
        candidate = images + (candidate - images).clamp(-epsilon, epsilon)
    return candidate.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=(42, 43, 44))
    args = parser.parse_args()
    seed = args.seed
    root = Path("results/profile_sweep_large")
    values = json.loads((root / "winner.json").read_text())["profile"]
    out = root / "additional_attacks" / ("profile_" + "_".join(map(str, values)))
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = Path("results/comparison_v1")
    model, _ = load_target(weights / "conditional_axon" / f"seed_{seed}", device)
    model.network.set_noise_in_eval(True)
    source = ProfileModel(load_baseline(weights / "baseline" / f"seed_{seed}", device), False)
    profile = torch.tensor(values, device=device)
    _, _, test = create_loaders(8, 8, seed)
    indices = torch.randperm(len(test.dataset), generator=torch.Generator().manual_seed(2026)).tolist()
    loader = DataLoader(Subset(test.dataset, indices), batch_size=8, num_workers=8)
    for name in ("fgsm", "bim"):
        for eps in (2, 4, 8):
            path = out / f"{name}_{seed}_eps{eps}.csv"
            if path.exists():
                continue
            set_seed(seed)
            counts = [0, 0, 0]
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                direct = attack(name, model, images, labels, profile, eps / 255, 16)
                transfer = attack(name, source, images, labels, None, eps / 255, 1)
                with torch.no_grad():
                    for i, inputs in enumerate((images, direct, transfer)):
                        prediction = averaged_logits(model, inputs, profile, 3).argmax(1)
                        counts[i] += (prediction == labels).sum().item()
            pending = path.with_suffix(".tmp")
            with pending.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["attack", "seed", "profile", "epsilon_px", "examples",
                                 "clean_accuracy", "white_accuracy", "transfer_accuracy"])
                writer.writerow([name, seed, json.dumps(values), eps, len(indices),
                                 *(n / len(indices) for n in counts)])
            pending.replace(path)
            print(path, flush=True)


if __name__ == "__main__":
    main()
