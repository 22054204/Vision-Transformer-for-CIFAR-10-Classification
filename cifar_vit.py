# ====================== Assignment 4 – Vision Transformer (Roll: 22054204) ======================
# Name : Ranjan Sharma | Section : CSE 24
# Model Name : CIFARViT_404  (6 layers, StepLR, ReLU MLP, custom naming)

import argparse
import hashlib
import json
import math
import random
import tarfile
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms

# ---- Roll Based Config ----
ROLL_ID = 22054204
# derive raw values from roll
HID_raw = 112 + (ROLL_ID % 8) * 16    # raw hidden dim (may be adjusted to be divisible by heads)
N_HEAD = 3 + (ROLL_ID % 5)            # heads from roll
PATCH_SZ = 10 + (ROLL_ID % 3) * 2
EPOCH_RUN = 11 + (ROLL_ID % 4)
LRATE = 5e-4
BATCH_SZ = 128
IMG_DIM, CLASS_NO = 32, 10

# ensure HID is divisible by heads by rounding HID up to nearest multiple of N_HEAD
if HID_raw % N_HEAD != 0:
    HID = HID_raw + ((N_HEAD - (HID_raw % N_HEAD)) % N_HEAD)
else:
    HID = HID_raw


def seed_run():
    np.random.seed(ROLL_ID)
    random.seed(ROLL_ID)
    torch.manual_seed(ROLL_ID)


# ---- Pad helper ----
def pad_img_to_patch(x, p):
    h, w = x.shape[-2:]
    H = (h + p - 1) // p * p
    W = (w + p - 1) // p * p
    return F.pad(x, (0, W - w, 0, H - h))

# ---- Patch embedding ----
class Patchify(nn.Module):
    def __init__(self, p=PATCH_SZ, ch=3, dim=HID):
        super().__init__()
        self.p = p
        self.map = nn.Conv2d(ch, dim, kernel_size=p, stride=p)
    def forward(self, x):
        x = pad_img_to_patch(x, self.p)
        x = self.map(x)                      # B x dim x H_p x W_p
        return x.flatten(2).transpose(1, 2)  # B x N_patches x dim

# ---- Multi-head attention ----
class AttBlock(nn.Module):
    def __init__(self, dim=HID, heads=N_HEAD):
        super().__init__()
        if heads <= 0 or dim % heads:
            raise ValueError(f"dim ({dim}) must be divisible by positive heads ({heads})")
        self.h, self.d = heads, dim // heads
        self.to_qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.snapshot = None
    def forward(self, x, capture=False):
        B, N, C = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, self.h, self.d).transpose(1, 2)
        k = k.view(B, N, self.h, self.d).transpose(1, 2)
        v = v.view(B, N, self.h, self.d).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d)
        att = att.softmax(dim=-1)
        self.snapshot = att.detach() if capture else None
        x = (att @ v).transpose(1, 2).reshape(B, N, C)
        return self.out(x)

# ---- Transformer Block ----
class EncoderLayer(nn.Module):
    def __init__(self, dim=HID, heads=N_HEAD):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.att = AttBlock(dim, heads)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim)
        )
    def forward(self, x, capture=False):
        x = x + self.att(self.norm1(x), capture)
        x = x + self.ff(self.norm2(x))
        return x

# ---- Full ViT ----
class CIFARViT_404(nn.Module):
    def __init__(self):
        super().__init__()
        self.patcher = Patchify()
        self.cls_vec = nn.Parameter(torch.zeros(1, 1, HID))
        self.pos_vec = nn.Parameter(torch.randn(1, 400, HID) * 0.02)
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(6)])   # 6 layers
        self.out_norm = nn.LayerNorm(HID)
        self.classifier = nn.Linear(HID, CLASS_NO)
    def forward(self, x, capture=False):
        x = self.patcher(x)
        B, N, _ = x.shape
        if N + 1 > self.pos_vec.size(1):
            raise ValueError("Patch grid plus CLS exceeds positional embedding capacity")
        cls = self.cls_vec.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_vec[:, :N + 1]
        for blk in self.layers:
            x = blk(x, capture and blk is self.layers[-1])
        return self.classifier(self.out_norm(x[:, 0]))
    def extract_att(self):
        return self.layers[-1].att.snapshot


# ---- Dataset ----
CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
CIFAR_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-10-python.tar.gz"
# SHA-256 published in keras/src/datasets/cifar10.py. Verify before reading pickled batches.
CIFAR_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"


def split_datasets(train, test):
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    train.transform = transforms.Compose([transforms.RandomHorizontalFlip(), preprocess])
    test.transform = preprocess
    vlen = len(train) // 10
    training, validation = random_split(
        train, [len(train) - vlen, vlen], generator=torch.Generator().manual_seed(ROLL_ID)
    )
    # Separate transform attributes, shared read-only image storage.
    validation.dataset = copy(train)
    validation.dataset.transform = preprocess
    return training, validation, test


def cifar_datasets(root):
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cifar-10-python.tar.gz"
    if not archive.exists():
        torch.hub.download_url_to_file(CIFAR_URL, str(archive), hash_prefix=CIFAR_SHA256)
    with archive.open("rb") as stream, TemporaryDirectory() as tmp:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CIFAR_SHA256:
            raise ValueError(f"Invalid CIFAR-10 checksum. Remove {archive} and retry.")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as bundle:
            bundle.extractall(tmp, filter="data")
        # torchvision materializes images in memory. Never unpickle an old extracted cache.
        train = datasets.CIFAR10(tmp, train=True, download=False)
        test = datasets.CIFAR10(tmp, train=False, download=False)
    for dataset, size in ((train, 50000), (test, 10000)):
        if (len(dataset) != size or tuple(dataset.classes) != CLASSES
                or set(dataset.targets) != set(range(CLASS_NO))):
            raise ValueError("Unexpected CIFAR-10 size, labels or class order")
    return split_datasets(train, test)


def loaders(parts, device, workers, batch_size=BATCH_SZ):
    return tuple(
        DataLoader(part, batch_size=batch_size, shuffle=i == 0, num_workers=workers,
                   pin_memory=device == "cuda", generator=torch.Generator().manual_seed(ROLL_ID + i))
        for i, part in enumerate(parts)
    )


def train_epoch(net, loader, opt, device):
    net.train()
    criterion = nn.CrossEntropyLoss()
    correct = total = 0
    for img, lbl in loader:
        img, lbl = img.to(device), lbl.to(device)
        opt.zero_grad()
        out = net(img)
        loss = criterion(out, lbl)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        opt.step()
        correct += (out.argmax(1) == lbl).sum().item()
        total += lbl.size(0)
    if not total:
        raise ValueError("Empty training loader")
    return correct / total


@torch.no_grad()
def evaluate(net, loader, device, capture=False):
    net.eval()
    targets, predictions = [], []
    attention = None
    for i, (img, lbl) in enumerate(loader):
        record = capture and i == 0
        logits = net(img.to(device), capture=record)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite evaluation logits")
        if record:
            attention = net.extract_att().cpu()
        targets.append(lbl.cpu())
        predictions.append(logits.argmax(1).cpu())
    if not targets:
        raise ValueError("Empty evaluation loader")
    yt, yp = torch.cat(targets).numpy(), torch.cat(predictions).numpy()
    return float(np.mean(yt == yp)), yt, yp, attention


def attention_map(att):
    # Average all samples and heads, retaining query and key axes.
    matrix = att.mean(dim=(0, 1))
    span = matrix.max() - matrix.min()
    if span == 0:
        return torch.zeros_like(matrix)
    return (matrix - matrix.min()) / span


def plots(folder, metrics, yt, yp, att):
    from matplotlib.figure import Figure
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    label = metrics["dataset"]
    fig = Figure()
    ax = fig.subplots()
    for key in ("train", "validation"):
        ax.plot(range(1, len(metrics[key]) + 1), metrics[key], marker="o", label=key)
    ax.set(title=f"{label} accuracy - Roll {ROLL_ID}", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    if len(metrics["train"]) <= 15:
        ax.set_xticks(range(1, len(metrics["train"]) + 1))
    ax.legend()
    fig.savefig(folder / "curve_404.png")

    cm = confusion_matrix(yt, yp, labels=range(CLASS_NO))
    fig = Figure(figsize=(9, 8), layout="constrained")
    ax = fig.subplots()
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(
        ax=ax, values_format="d", cmap="Greens", xticks_rotation=45
    )
    ax.set_title(f"{label} confusion matrix - validation-selected epoch {metrics['best_epoch']}")
    fig.savefig(folder / "cm_404.png")

    fig = Figure(layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(attention_map(att).numpy(), cmap="coolwarm", vmin=0, vmax=1)
    ax.set(title=f"{label} - last layer, first {len(att)} test images, mean of {N_HEAD} heads",
           xlabel="Key (0 = CLS)", ylabel="Query (0 = CLS)")
    fig.colorbar(image, ax=ax, label="Min-max scaled mean attention")
    fig.savefig(folder / "att_404.png")


def fit(net, train, val, device, epochs, folder, metrics):
    opt = torch.optim.Adam(net.parameters(), lr=LRATE)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.7)
    best = -1.0
    for ep in range(1, epochs + 1):
        accuracy = train_epoch(net, train, opt, device)
        val_accuracy, _, _, _ = evaluate(net, val, device)
        metrics["train"].append(accuracy)
        metrics["validation"].append(val_accuracy)
        metrics["lr"].append(opt.param_groups[0]["lr"])
        print(f"[EPOCH {ep}/{epochs}] train={accuracy:.4f} | val={val_accuracy:.4f}", flush=True)
        if val_accuracy > best:
            best = val_accuracy
            metrics["best_epoch"] = ep
            torch.save(net.state_dict(), folder / "best_404.pth")
        scheduler.step()
    torch.save(net.state_dict(), folder / "model_404.pth")
    net.load_state_dict(torch.load(folder / "best_404.pth", map_location=device, weights_only=True))


def run(parts, output, device, workers=0, epochs=EPOCH_RUN, smoke=False):
    train, val, test = loaders(parts, device, workers)
    net = CIFARViT_404().to(device)
    metrics = dict(dataset="Synthetic smoke test" if smoke else "CIFAR-10", seed=ROLL_ID,
                   train=[], validation=[], lr=[], sizes=[len(part) for part in parts])
    output = output.absolute()
    output.mkdir(parents=True, exist_ok=True)
    archive = output.parent / (output.name + ".zip")
    # Isolate this run from stale checkpoints and unrelated files in the output directory.
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        fit(net, train, val, device, epochs, folder, metrics)
        acc, yt, yp, att = evaluate(net, test, device, capture=True)
        metrics["test_accuracy"] = acc
        plots(folder, metrics, yt, yp, att)
        (folder / "metrics_404.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        names = ("model_404.pth", "best_404.pth", "curve_404.png", "cm_404.png",
                 "att_404.png", "metrics_404.json")
        bundle = folder / "outputs.zip"
        with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as z:
            for name in names:
                z.write(folder / name, name)
        with ZipFile(bundle) as z:
            if z.namelist() != list(names) or z.testzip() is not None:
                raise OSError("Output ZIP failed integrity verification")
        for name in names:
            (folder / name).replace(output / name)
        bundle.replace(archive)
    if not smoke:
        print(f"CIFAR-10 test accuracy={acc:.4f} (epoch {metrics['best_epoch']})")
    print(f"Saved {archive}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train CIFARViT_404 and evaluate the best validation checkpoint.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, help="Results folder (default: vit_404 or vit_404_smoke)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=EPOCH_RUN)
    parser.add_argument("--smoke", action="store_true", help="One synthetic training step, no download")
    args = parser.parse_args()
    if args.workers < 0 or args.epochs < 1:
        parser.error("workers must be non-negative and epochs must be positive")
    device = args.device
    if device != "cpu" and not torch.cuda.is_available():
        if device == "cuda":
            print("CUDA unavailable, falling back to CPU.")
        device = "cpu"
    elif device == "auto":
        device = "cuda"
    seed_run()
    print(f"Device={device} dim={HID} heads={N_HEAD} patch={PATCH_SZ}")
    if args.smoke:
        print("Synthetic smoke test only. Scores have no benchmark meaning.")
        parts = tuple(TensorDataset(torch.randn(n, 3, IMG_DIM, IMG_DIM), torch.arange(n) % CLASS_NO)
                      for n in (8, 4, 5))
    else:
        parts = cifar_datasets(args.data_dir)
    output = args.output_dir or Path("vit_404_smoke" if args.smoke else "vit_404")
    run(parts, output, device, args.workers, 1 if args.smoke else args.epochs, args.smoke)


if __name__ == "__main__":
    main()
