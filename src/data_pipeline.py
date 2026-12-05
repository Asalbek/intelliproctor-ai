import os
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(image_size: int = 128) -> transforms.Compose:
    """Augmentation pipeline for training ProctoringCNNv2."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_eval_transforms(image_size: int = 128) -> transforms.Compose:
    """Deterministic preprocessing pipeline for validation, test, and live inference."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def inspect_dataset_splits(dataset_dir: str = "dataset") -> dict:
    """Summarize class counts across train, valid, and test splits."""
    summary = {}
    for split in ("train", "valid", "test"):
        split_path = os.path.join(dataset_dir, split)
        if not os.path.isdir(split_path):
            continue
        ds = datasets.ImageFolder(split_path)
        counts = {cls_name: 0 for cls_name in ds.classes}
        for _, label in ds.samples:
            counts[ds.classes[label]] += 1
        summary[split] = {"total": len(ds), "classes": counts}
    return summary


if __name__ == "__main__":
    print(inspect_dataset_splits())
