"""PyTorch dataset and transforms."""
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import SPLIT_DIR, resolve_raw_path

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_transforms(img_size=224, train=True, augment=True):
    if train and augment:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(0.2, 0.2, 0.15, 0.02),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            T.RandomErasing(p=0.2, scale=(0.02, 0.1)),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class OralDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.paths = frame.path.tolist()
        self.labels = frame.label_idx.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(resolve_raw_path(self.paths[i])).convert("RGB")
        return self.transform(img), self.labels[i]


def load_splits(scheme="group"):
    """Return train/val/test frames for the 'group' (leakage-free), 'random' (naive) or
    'cv0'/'cv1'/'cv2' (group K-fold) split."""
    df = pd.read_csv(SPLIT_DIR / "splits.csv")
    col = f"split_{scheme}"
    train = df[df[col] == "train"]
    val, test = df[df[col] == "val"], df[df[col] == "test"]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def make_loaders(scheme="group", img_size=224, batch_size=32, augment=True, workers=6):
    train, val, test = load_splits(scheme)
    kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    loaders = {
        "train": DataLoader(OralDataset(train, build_transforms(img_size, True, augment)),
                            shuffle=True, drop_last=True, **kw),
        "val": DataLoader(OralDataset(val, build_transforms(img_size, False)), shuffle=False, **kw),
        "test": DataLoader(OralDataset(test, build_transforms(img_size, False)), shuffle=False, **kw),
    }
    counts = torch.bincount(torch.tensor(train.label_idx.values), minlength=6).float()
    return loaders, (train, val, test), counts
