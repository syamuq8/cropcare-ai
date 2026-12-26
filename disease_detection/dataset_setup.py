"""Dataset inspection, setup instructions, and train/validation/test splitter for PlantVillage & crop datasets."""

import os
import shutil
import random
from pathlib import Path

from config import Config


VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def inspect_dataset_directories():
    """Count classes and images currently organized inside datasets/train, validation, and test."""
    summary = {}
    for split_name, split_dir in [
        ("train", Config.TRAIN_DIR),
        ("validation", Config.VALIDATION_DIR),
        ("test", Config.TEST_DIR),
    ]:
        classes = {}
        total_images = 0
        if os.path.isdir(split_dir):
            for entry in sorted(os.listdir(split_dir)):
                class_path = os.path.join(split_dir, entry)
                if os.path.isdir(class_path):
                    count = sum(
                        1
                        for fname in os.listdir(class_path)
                        if os.path.splitext(fname)[1].lower() in VALID_IMAGE_EXTS
                    )
                    classes[entry] = count
                    total_images += count
        summary[split_name] = {
            "path": split_dir,
            "num_classes": len(classes),
            "total_images": total_images,
            "classes": classes,
        }
    summary["ready_for_training"] = (
        summary["train"]["num_classes"] >= 2
        and summary["train"]["total_images"] >= 20
        and summary["validation"]["num_classes"] >= 2
        and summary["validation"]["total_images"] >= 10
    )
    return summary


def split_raw_dataset(source_dir, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Split an unsplit class-folder dataset directory into datasets/train,
    datasets/validation, and datasets/test while preserving class names.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"Source dataset folder does not exist: {source_dir}")

    rng = random.Random(seed)
    Config.ensure_directories()

    stats = {}
    for class_name in sorted(os.listdir(source_dir)):
        class_src = os.path.join(source_dir, class_name)
        if not os.path.isdir(class_src):
            continue
        files = [
            f for f in sorted(os.listdir(class_src))
            if os.path.splitext(f)[1].lower() in VALID_IMAGE_EXTS
        ]
        if not files:
            continue
        rng.shuffle(files)

        n_total = len(files)
        n_train = max(1, int(n_total * train_ratio))
        n_val = max(1, int(n_total * val_ratio)) if n_total >= 3 else 0
        if n_train + n_val >= n_total and n_total >= 3:
            n_train = n_total - 2
            n_val = 1

        splits = {
            "train": (Config.TRAIN_DIR, files[:n_train]),
            "validation": (Config.VALIDATION_DIR, files[n_train:n_train + n_val]),
            "test": (Config.TEST_DIR, files[n_train + n_val:]),
        }

        stats[class_name] = {}
        for split_name, (target_root, split_files) in splits.items():
            target_dir = Path(target_root) / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for fname in split_files:
                shutil.copy2(os.path.join(class_src, fname), target_dir / fname)
            stats[class_name][split_name] = len(split_files)

    return stats


def print_dataset_instructions():
    """Print clear instructions for obtaining PlantVillage, Rice, Maize, and Banana datasets."""
    print(
        """
===========================================================================
DATASET SETUP INSTRUCTIONS (Tomato, Paddy/Rice, Maize, Banana)
===========================================================================
1. Recommended Public Datasets:
   - Tomato & Maize: PlantVillage Dataset (Kaggle: emmarex/plantdisease or
     abdallahalidev/plantvillage-dataset)
   - Paddy/Rice: Mendeley Rice Leaf Diseases / Kaggle Rice Leaf Disease Dataset
     (Bacterial_blight, Blast, Brown_spot, Tungro, healthy)
   - Banana: BananaLSD (Mendeley Data) — Cordana, Pestalotiopsis, Sigatoka, healthy

2. Expected Directory Layout:
   datasets/
     train/
       Tomato___Early_blight/
       Tomato___Late_blight/
       Tomato___healthy/
       Rice___Blast/
       ...
     validation/
       <same class folder names>
     test/
       <same class folder names>

3. Automatic Split Helper:
   Place unsplit class folders into a temporary folder (e.g. ./raw_dataset/)
   and run:
     python -m disease_detection.dataset_setup --split ./raw_dataset

4. Train MobileNetV2 Classifier:
     python -m disease_detection.train_model --epochs 15 --fine-tune-epochs 5
===========================================================================
"""
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect or split plant disease datasets.")
    parser.add_argument("--split", type=str, help="Path to unsplit class-organized dataset folder.")
    parser.add_argument("--inspect", action="store_true", help="Inspect current train/validation/test counts.")
    args = parser.parse_args()

    if args.split:
        result = split_raw_dataset(args.split)
        print(f"Split complete across {len(result)} classes.")
    elif args.inspect:
        import json
        print(json.dumps(inspect_dataset_directories(), indent=2))
    else:
        print_dataset_instructions()
