import os
import random
import shutil
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, WeightedRandomSampler


BATCH_SIZE = 32
EPOCHS     = 15
LR         = 0.001
IMG_SIZE   = 128
DATA_ROOT  = "./dataset"
SEED       = 42


def find_class_folders(root):
    root       = Path(root)
    candidates = []
    for folder in root.rglob("*"):
        if not folder.is_dir():
            continue
        images = [
            f for f in folder.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
        if len(images) > 5:
            candidates.append(folder)
    result = []
    for c in candidates:
        is_parent = any(
            str(o).startswith(str(c) + os.sep)
            for o in candidates if o != c
        )
        if not is_parent:
            result.append(c)
    return result


def structure_dataset(src_root, dst_root, split=0.8):
    random.seed(SEED)
    dst_root      = Path(dst_root)
    class_folders = find_class_folders(src_root)

    if not class_folders:
        raise RuntimeError(f"No image folders found under {src_root}")

    print("Structuring dataset:")
    for cls_folder in class_folders:
        cls_name = cls_folder.name.lower().strip()
        target   = (
            "normal"
            if cls_name in {"normal", "healthy", "negative"}
            else "white_eye"
        )

        imgs = [
            f for f in cls_folder.iterdir()
            if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
        random.shuffle(imgs)
        cut = int(len(imgs) * split)

        for phase, subset in [("train", imgs[:cut]), ("val", imgs[cut:])]:
            out = dst_root / phase / target
            out.mkdir(parents=True, exist_ok=True)
            for p in subset:
                shutil.copy(p, out / f"{cls_name}_{p.name}")

        print(f"  {cls_folder.name:30s} -> {target:10s} | "
              f"train: {cut}  val: {len(imgs) - cut}")


def build_loaders(data_root):
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(
        os.path.join(data_root, "train"), transform=train_transform
    )
    val_ds = datasets.ImageFolder(
        os.path.join(data_root, "val"), transform=val_transform
    )

    assert train_ds.class_to_idx.get("white_eye") == 1, (
        "Label mismatch: white_eye must map to 1. Re-check folder names."
    )

    counts = torch.zeros(2)
    for _, label in train_ds:
        counts[label] += 1
    print(f"\nClass counts  normal: {int(counts[0])}  "
          f"white_eye: {int(counts[1])}")

    sample_weights = [1.0 / counts[l].item() for l in train_ds.targets]
    sampler        = WeightedRandomSampler(sample_weights, len(sample_weights))

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE,
        sampler=sampler, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=2, pin_memory=True
    )
    return train_loader, val_loader, counts


def build_model(device, class_weights):
    model = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.DEFAULT
    )
    for p in model.features[:-3].parameters():
        p.requires_grad = False

    last_i = max(
        i for i, layer in enumerate(model.classifier)
        if isinstance(layer, nn.Linear)
    )
    model.classifier[last_i] = nn.Linear(
        model.classifier[last_i].in_features, 2
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )
    return model.to(device), criterion, optimizer, scheduler


def train(model, criterion, optimizer, scheduler,
          train_loader, val_loader, device):
    best_acc = 0.0

    print(f"\n{'Epoch':>6} | {'Loss':>7} | {'Acc':>6} | "
          f"{'Recall':>7} | {'Prec':>6} | {'F1':>6}")
    print("-" * 52)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()

        model.eval()
        correct = total = tp = fn = fp = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y    = x.to(device), y.to(device)
                _, pred = torch.max(model(x), 1)
                total   += y.size(0)
                correct += (pred == y).sum().item()
                tp      += ((pred == 1) & (y == 1)).sum().item()
                fn      += ((pred == 0) & (y == 1)).sum().item()
                fp      += ((pred == 1) & (y == 0)).sum().item()

        acc  = 100 * correct / total
        rec  = 100 * tp / (tp + fn + 1e-8)
        prec = 100 * tp / (tp + fp + 1e-8)
        f1   = 2 * prec * rec / (prec + rec + 1e-8)

        marker = " *" if acc > best_acc else ""
        print(f"{epoch+1:>6} | {running_loss/len(train_loader):>7.4f} | "
              f"{acc:>5.1f}% | {rec:>6.1f}% | "
              f"{prec:>5.1f}% | {f1:>5.1f}%{marker}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "lumina_best.pth")

    print(f"\nBest accuracy: {best_acc:.2f}%")
    return best_acc


def export(model, device):
    model.load_state_dict(
        torch.load("lumina_best.pth", map_location="cpu")
    )
    model.to("cpu").eval()

    dummy  = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    traced = torch.jit.trace(model, dummy)
    torch.jit.save(traced, "lumina_eye_classifier.pt")

    verification = torch.jit.load("lumina_eye_classifier.pt")
    out = verification(dummy)
    print(f"Export verified  shape: {out.shape}  "
          f"size: {os.path.getsize('lumina_eye_classifier.pt')/1024:.1f} KB")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not os.path.exists(DATA_ROOT):
        raise RuntimeError(
            f"Dataset not found at {DATA_ROOT}. "
            "Run structure_dataset() first."
        )

    train_loader, val_loader, counts = build_loaders(DATA_ROOT)

    class_weights = torch.tensor([
        (counts[0] + counts[1]) / (2 * counts[0]),
        (counts[0] + counts[1]) / (2 * counts[1]),
    ])

    model, criterion, optimizer, scheduler = build_model(
        device, class_weights
    )

    train(model, criterion, optimizer, scheduler,
          train_loader, val_loader, device)

    export(model, device)
    print("Done.")


if __name__ == "__main__":
    main()
