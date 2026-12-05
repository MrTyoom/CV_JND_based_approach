import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET100 = "bestornot04/imagenet-100"
REVISION = "5238ec9e4711421604a48967bcc6245b4bbb9e4d"


def class_count(dataset_name):
    return 100 if dataset_name == IMAGENET100 else 257


class ImageNet100Dataset(Dataset):
    def __init__(self, split, transform):
        self.split = split
        self.transform = transform
        self.image_key = next(k for k in ("jpg", "jpeg", "png", "image") if k in split.column_names)

    def __len__(self):
        return len(self.split)

    def __getitem__(self, index):
        item = self.split[index]
        metadata = item.get("json", {})
        label = item.get("cls", item.get("label"))
        if label is None and isinstance(metadata, dict):
            label = metadata.get("label", metadata.get("class_idx"))
        if label is None or not 0 <= int(label) < 100:
            raise ValueError(f"Expected ImageNet-100 label 0..99; fields: {list(item)}")
        return self.transform(item[self.image_key].convert("RGB")), int(label)


class CaltechDataset(Dataset):
    def __init__(self, split, transform):
        self.split = split
        self.transform = transform

    def __len__(self):
        return len(self.split)

    def __getitem__(self, index):
        item = self.split[index]
        image = item["image"].convert("RGB")
        return self.transform(image), int(item["label"]) - 1


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)


def create_loaders(batch_size, workers, seed, dataset_name="ilee0022/Caltech-256"):
    if dataset_name == IMAGENET100:
        files = {s: f"hf://datasets/{IMAGENET100}@{REVISION}/data/{s}-*.tar"
                 for s in ("train", "validation", "test")}
        dataset = load_dataset("webdataset", data_files=files)
    else:
        dataset = load_dataset(dataset_name)
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
        ]
    )
    wrapper = CaltechDataset
    if dataset_name == IMAGENET100:
        wrapper = ImageNet100Dataset
        train_transform = transforms.Compose([transforms.Resize((224, 224)),
                                              transforms.RandomHorizontalFlip(), transforms.ToTensor()])
        test_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        wrapper(dataset["train"], train_transform),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    validation_loader = DataLoader(
        wrapper(dataset["validation"], test_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        wrapper(dataset["test"], test_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    return train_loader, validation_loader, test_loader
