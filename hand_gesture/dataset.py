"""
dataset.py - Dataset class and data augmentation for training
"""
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from .config import (
    DATASET_DIR, IMG_SIZE, GESTURES, VAL_SPLIT, TEST_SPLIT, SPLIT_GAP,
    BATCH_SIZE, AUGMENTATION
)


def _capture_number(img_name):
    """Capture order of '<gesture>_0042.jpg' (42). Files without a number sort last."""
    number = os.path.splitext(img_name)[0].rsplit("_", 1)[-1]
    return int(number) if number.isdigit() else float("inf")


class HandGestureDataset(Dataset):
    """
    PyTorch Dataset that loads hand gesture images from a directory.

    Directory layout:
        dataset/
        ├── fist/
        │   ├── fist_0000.jpg
        │   ├── fist_0001.jpg
        │   └── ...
        ├── open_palm/
        │   └── ...
        └── ...                (one folder per gesture in config.GESTURES)

    Samples are kept in capture order (by file number) within each class,
    so get_dataloaders() can split them chronologically.
    """

    def __init__(self, root_dir=DATASET_DIR, transform=None):
        """
        Args:
            root_dir: Path to the dataset directory
            transform: Torchvision transforms to apply
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []  # List of (image_path, label_index)
        self.classes = GESTURES

        # Load all images from the subdirectories
        for label_idx, gesture_name in enumerate(self.classes):
            gesture_dir = os.path.join(root_dir, gesture_name)
            if not os.path.exists(gesture_dir):
                print(f"⚠ Warning: directory '{gesture_name}' does not exist, skipping.")
                continue

            img_names = sorted(os.listdir(gesture_dir), key=lambda n: (_capture_number(n), n))
            for img_name in img_names:
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    img_path = os.path.join(gesture_dir, img_name)
                    self.samples.append((img_path, label_idx))

        print(f"✓ Loaded {len(self.samples)} images from {len(self.classes)} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load the image and convert to RGB
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


def get_train_transform():
    """Transform for training data (with augmentation)."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=AUGMENTATION["random_horizontal_flip"]),
        transforms.RandomRotation(degrees=AUGMENTATION["random_rotation"]),
        transforms.ColorJitter(
            brightness=AUGMENTATION["color_jitter_brightness"],
            contrast=AUGMENTATION["color_jitter_contrast"],
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225],    # ImageNet std
        ),
    ])


def get_val_transform():
    """Transform for validation data (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def get_inference_transform():
    """Transform for inference (same as val, used for real-time prediction)."""
    return get_val_transform()


def chronological_split(dataset, val_split=VAL_SPLIT, test_split=TEST_SPLIT, gap=SPLIT_GAP):
    """
    Split each class in capture order: oldest images → train, then val, newest → test.

    Consecutive frames (0.15s apart) are near-duplicates. A random split puts
    copies of the same moment in train and in val/test, so accuracy looks far
    better than it is on a new session. Keeping time blocks together, and
    dropping `gap` frames at each boundary, avoids that.

    Returns:
        train_idx, val_idx, test_idx: lists of indices into dataset.samples
    """
    by_class = {}
    for idx, (_, label) in enumerate(dataset.samples):
        by_class.setdefault(label, []).append(idx)   # Already in capture order

    train_idx, val_idx, test_idx = [], [], []
    for label, indices in by_class.items():
        n = len(indices)
        n_test = int(round(n * test_split))
        n_val = int(round(n * val_split))
        test_start = n - n_test
        val_start = test_start - n_val
        if val_start - gap <= 0:
            raise ValueError(
                f"Too few images for class '{dataset.classes[label]}' ({n}) to split "
                f"into train/val/test. Collect more data first."
            )
        train_idx += indices[:val_start - gap]
        val_idx += indices[val_start:test_start - gap]
        test_idx += indices[test_start:]
    return train_idx, val_idx, test_idx


def get_dataloaders(root_dir=DATASET_DIR, batch_size=BATCH_SIZE):
    """
    Create train, validation and test DataLoaders (chronological split per class).

    Returns:
        train_loader, val_loader, test_loader, dataset
    """
    # Same files, two transforms: augmentation for train only
    train_base = HandGestureDataset(root_dir=root_dir, transform=get_train_transform())
    eval_base = HandGestureDataset(root_dir=root_dir, transform=get_val_transform())

    if len(train_base) == 0:
        raise ValueError(
            f"Dataset is empty! Collect data first with:\n"
            f"  python main.py --mode collect"
        )

    train_idx, val_idx, test_idx = chronological_split(train_base)

    train_loader = DataLoader(
        Subset(train_base, train_idx), batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        Subset(eval_base, val_idx), batch_size=batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        Subset(eval_base, test_idx), batch_size=batch_size, shuffle=False, num_workers=0
    )

    print(f"✓ Train: {len(train_idx)} | Val: {len(val_idx)} | Test: {len(test_idx)} samples "
          f"(split in capture order, {SPLIT_GAP}-frame gap)")
    return train_loader, val_loader, test_loader, train_base


# === Quick test ===
if __name__ == "__main__":
    print("Checking dataset...")
    try:
        train_loader, val_loader, test_loader, dataset = get_dataloaders()
        for images, labels in train_loader:
            print(f"Batch shape: {images.shape}, Labels: {labels[:5]}")
            break
    except ValueError as e:
        print(f"Error: {e}")
