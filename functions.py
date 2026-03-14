import torch
from torch.utils.data import Dataset
from PIL import Image


class SegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, image_transform=None, mask_transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.image_transform = image_transform
        self.mask_transform = mask_transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert('RGB')
        mask = Image.open(self.mask_paths[idx]).convert('L')
        if self.image_transform: img = self.image_transform(img)
        if self.mask_transform: mask = self.mask_transform(mask)
        mask = (mask > 0.5).float()
        return img, mask

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    epoch_loss = 0.0
    total_batches = len(loader)

    for batch_idx, (imgs, masks) in enumerate(loader):
        progress = (batch_idx + 1) / total_batches * 100
        print(f"Batch {batch_idx + 1}/{total_batches} - {progress:.2f}% complet", end="\r")

        imgs = imgs.to(device)
        masks = masks.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    print()
    return epoch_loss / total_batches


def evaluate(model, loader, criterion, device):
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for imgs, masks in loader:
            imgs = imgs.to(device)
            masks = masks.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            val_loss += loss.item()
    return val_loss / len(loader)

def compute_iou(pred, target):
    pred = pred.squeeze().cpu().numpy().astype(bool)
    target = target.squeeze().cpu().numpy().astype(bool)
    intersection = (pred & target).sum()
    union = (pred | target).sum()
    if union == 0:
        return 1.0
    return intersection / union


def compute_dice(pred, target):
    pred = pred.squeeze().cpu().numpy().astype(bool)
    target = target.squeeze().cpu().numpy().astype(bool)
    intersection = (pred & target).sum()
    eps = 1e-6
    return (2 * intersection) / (pred.sum() + target.sum() + eps)