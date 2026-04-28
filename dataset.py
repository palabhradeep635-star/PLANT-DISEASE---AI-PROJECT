import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch
import config

class PlantDiseaseDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir  = root_dir
        self.transform = transform
        self.classes   = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

        self.samples = []
        for cls in self.classes:
            cls_path = os.path.join(root_dir, cls)
            for fname in os.listdir(cls_path):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append((os.path.join(cls_path, fname),
                                         self.class_to_idx[cls]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = np.array(Image.open(img_path).convert("RGB"))
        if self.transform:
            image = self.transform(image=image)["image"]
        return image, label


def get_transforms():
    train_tf = A.Compose([
        A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.3),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.4),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    val_tf = A.Compose([
        A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    return train_tf, val_tf


def get_dataloaders():
    train_tf, val_tf = get_transforms()

    full_ds  = PlantDiseaseDataset(config.DATA_DIR, transform=train_tf)
    total    = len(full_ds)
    val_sz   = int(total * config.VAL_SPLIT)
    test_sz  = int(total * config.TEST_SPLIT)
    train_sz = total - val_sz - test_sz

    gen = torch.Generator().manual_seed(config.SEED)
    train_ds, val_ds, test_ds = random_split(
        full_ds, [train_sz, val_sz, test_sz], generator=gen
    )

    val_ds.dataset.transform  = val_tf
    test_ds.dataset.transform = val_tf

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                               shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=config.BATCH_SIZE,
                               shuffle=False, num_workers=0, pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=config.BATCH_SIZE,
                               shuffle=False, num_workers=0, pin_memory=False)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    print(f"Classes ({len(full_ds.classes)}): {full_ds.classes[:3]} ...")
    return train_loader, val_loader, test_loader, full_ds.classes