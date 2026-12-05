"""Full-test evaluation for one ImageNet-100 inference profile and epsilon."""
import argparse
import json
import math
from pathlib import Path

import torch

from data import IMAGENET100, create_loaders
from evaluate_comparison import best_pgd, load_target
from evaluate_conditional import averaged_logits, eot_fgsm, set_seed

PGD_STEPS = 10


class NoiselessBackward(torch.nn.Module):
    """BPDA: sample noisy logits forward, use the same conditioner without noise backward."""
    def __init__(self, target):
        super().__init__()
        self.target = target

    def forward(self, images, profile):
        with torch.no_grad():
            observed = self.target(images, profile)
        if not torch.is_grad_enabled():
            return observed
        self.target.network.set_noise_in_eval(False)
        try:
            surrogate = self.target(images, profile)
        finally:
            self.target.network.set_noise_in_eval(True)
        return observed + (surrogate - surrogate.detach())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/imagenet100"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", nargs=4, type=float, required=True)
    parser.add_argument("--epsilon", type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument("--attack", choices=("fgsm", "pgd"), required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target, _ = load_target(args.root / "conditional" / f"seed_{args.seed}", device)
    source, _ = load_target(args.root / "baseline" / f"seed_{args.seed}", device)
    maximum = target.network.model.conditioner.max_sigma
    if not all(math.isfinite(x) and 0 <= x <= maximum for x in args.profile):
        parser.error(f"profile must be in [0,{maximum}]")
    profile = torch.tensor(args.profile, device=device)
    target.network.set_noise_in_eval(True)
    proxy = NoiselessBackward(target)
    folder = args.root / "test" / f"seed_{args.seed}" / "_".join(map(str, args.profile))
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / f"{args.attack}_{args.epsilon}.json"
    if result.exists():
        return
    _, _, loader = create_loaders(8, 8, args.seed, IMAGENET100)
    eps = args.epsilon / 255
    mc = 3 if any(args.profile) else 1
    counts = dict.fromkeys(("baseline_clean", "clean", "baseline_direct", "transfer", "white_eot", "white_bpda"), 0)
    total = 0

    def attack(model, inputs, labels, condition, eot, samples):
        if args.attack == "fgsm":
            return eot_fgsm(model, inputs, labels, condition, eps, eot)
        return best_pgd(model, inputs, labels, condition, eps, PGD_STEPS, eot, samples, 1)

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        set_seed(args.seed * 100000 + total)
        transferred = attack(source, inputs, labels, None, 1, 1)
        direct = attack(target, inputs, labels, profile, 8 if mc > 1 else 1, mc)
        bpda = attack(proxy, inputs, labels, profile, 1, mc)
        with torch.no_grad():
            for key, images in (("baseline_clean", inputs), ("baseline_direct", transferred)):
                counts[key] += (source(images).argmax(1) == labels).sum().item()
            for key, images in (("clean", inputs), ("transfer", transferred),
                                ("white_eot", direct), ("white_bpda", bpda)):
                counts[key] += (averaged_logits(target, images, profile, mc).argmax(1) == labels).sum().item()
        total += len(labels)
    temp = result.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(profile=args.profile, seed=args.seed, epsilon_px=args.epsilon,
                                    attack=args.attack, examples=total,
                                    pgd_steps=PGD_STEPS if args.attack == "pgd" else None,
                                    accuracy={k: v / total for k, v in counts.items()}), indent=2))
    temp.replace(result)


if __name__ == "__main__":
    main()
