# Vision Transformer for CIFAR-10 Classification

**CIFARViT_404** is a 2,553,106-parameter image classifier built from scratch in PyTorch. The task is to predict one of ten object classes from a 32 × 32 RGB image. The implementation exposes the patch projection, attention weights and residual paths so you can inspect how a small transformer processes an image.

Ranjan Sharma · Roll 22054204 · CSE 24 · Assignment 4, Vision Transformer Implementation

[Revised academic report (PDF)](Report.pdf) · [Original November 2025 submission](https://github.com/22054204/Vision-Transformer-for-CIFAR-10-Classification/blob/34e85993a028f4e3a008f19b2268e92bf7592bd3/Report.pdf)

## Verified results · 11 epochs

CIFARViT_404 achieved **59.86% test accuracy** (5,986 of 10,000 images) after training from scratch on CPU with seed `22054204`. Validation accuracy peaked at epoch 11, so the best and final checkpoints contained identical weights. Reloading the saved checkpoint reproduced both the validation and test scores.

| Split | Images | Accuracy |
| --- | ---: | ---: |
| Training, measured during epoch 11 | 45,000 | 76.51% |
| Validation, epoch 11 | 5,000 | 59.02% |
| Test, validation-selected checkpoint | 10,000 | **59.86%** |

**[Download the verified 11-epoch model (vit_404.zip, 18.1 MiB)](https://github.com/22054204/Vision-Transformer-for-CIFAR-10-Classification/releases/download/v1.0.0/vit_404.zip)** · [Release notes](https://github.com/22054204/Vision-Transformer-for-CIFAR-10-Classification/releases/tag/v1.0.0)

The ZIP contains both PyTorch checkpoints, the metrics for all 11 epochs and the three plots below. It was published after the revised report.

SHA-256 `cb644d7d1bf94b680ab30a0e8e74bc54c2c9b962c88af14cd1b3e5644a1ff510`

### Training and validation curves

![Training accuracy rose from 35.73% to 76.51% while validation accuracy rose from 42.86% to 59.02% over 11 epochs.](figures/accuracy.png)

From epoch 6 to epoch 11, training accuracy increased by 14.74 percentage points while validation accuracy increased by 1.90 points. The widening gap suggests overfitting.

### Test confusion matrix

![Confusion matrix for all 10,000 test images, with true classes in rows and predicted classes in columns.](figures/confusion-matrix.png)

The model correctly classified 779 of 1,000 ships and 347 of 1,000 cats. Its most frequent error was mistaking cats for dogs, which happened 310 times.

### Attention map

![Last-layer attention averaged over seven heads and the first 128 test images. Key token 5 receives the strongest mean attention across queries.](figures/attention.png)

Token 0 is CLS. Tokens 1–9 follow the 3 × 3 patch grid in row-major order. The bright column at key 5 corresponds to the center patch. This min-max scaled average describes the batch and cannot explain an individual prediction.

### Earlier measurements

| Evaluation | Test accuracy | What was measured |
| --- | ---: | --- |
| Original archived confusion matrix | 58.16% | The diagonal sums to 5,816 correct predictions out of 10,000. The test transform included random flips. |
| Recovered weights, re-evaluated on CPU | 58.44% | 5,844 of 10,000 with the deterministic test transform below. No retraining. |
| CPU integration check, one epoch | 43.47% | Training accuracy was 35.73% and validation accuracy was 42.86%. |

The November 2025 submission gave an approximate 73–76% test range that the archived results do not support. The revised report separates those historical figures from the verified 11-epoch run. It also shows how padding produces **nine** patches (page 4) and includes the full epoch table, per-class results and attention analysis (pages 10–14).

The [original output ZIP from commit 94b793b](https://raw.githubusercontent.com/22054204/Vision-Transformer-for-CIFAR-10-Classification/94b793bd74be2e8ec8dabc6030526e7b2d2df43c/vit_404%5B1%5D.zip) contains the historical weights and three plots. Its SHA-256 is `ac7a33fde790883de4289b7a1cf2b0584c171d7f1b29afc9f54fa08a1f4f042b`. The original attention plot averaged the last 16 test images. The 11-epoch run above uses the first 128.

<details>
<summary>Reproduce the 58.44% CPU evaluation</summary>

After installation, save the linked original ZIP as `vit_404[1].zip` in the project root and run the following Python there. The digest check pins the archive to the recovered version. Only load checkpoints from trusted sources, even with [weights-only loading](https://docs.pytorch.org/docs/2.15/notes/serialization.html#torch-load-with-weights-only-true).

```python
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import torch
import cifar_vit as vit

raw = Path("vit_404[1].zip").read_bytes()
if sha256(raw).hexdigest() != "ac7a33fde790883de4289b7a1cf2b0584c171d7f1b29afc9f54fa08a1f4f042b":
    raise ValueError("Unexpected historical archive")
with ZipFile(BytesIO(raw)) as archive:
    weights = BytesIO(archive.read("model_404.pth"))
model = vit.CIFARViT_404()
model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
_, _, test = vit.loaders(vit.cifar_datasets(Path("data")), "cpu", workers=0)
accuracy, _, _, _ = vit.evaluate(model, test, "cpu")
print(f"{accuracy:.2%}")
```

</details>

## Model

```text
RGB input [B, 3, 32, 32] → zero-pad bottom and right to 36 × 36
    → Conv2d(kernel=stride=12) → 3 × 3 grid → [B, 9, 182]
    → prepend CLS + add learned positions → [B, 10, 182]
    → 6 × (pre-LayerNorm attention + residual, pre-LayerNorm MLP + residual)
    → CLS → LayerNorm → linear classifier → [B, 10] logits
```

| Setting | Assignment configuration |
| --- | --- |
| Width | Roll-derived 176, rounded up to 182 for 7 heads of 26 features |
| Attention | Joint Q/K/V projection, dot products divided by √26, softmax over keys |
| Feed-forward | 182 → 728 → ReLU → 182 |
| Positions | 10 of 400 learned positions used, preserving original checkpoint shapes |
| Training | 11 epochs, batch size 128, cross-entropy, Adam |
| Learning rate | StepLR multiplies by 0.7 every 5 epochs. Rates are 0.0005, 0.00035 and 0.000245. |

## Run locally

Use **64-bit Python 3.12–3.14** in a fresh environment. Windows CPU testing used Python 3.14.10. For macOS the pinned PyTorch wheel requires Apple silicon and macOS 14 or newer. Avoid Python 3.14.1, which this torchvision release excludes.

```bash
git clone https://github.com/22054204/Vision-Transformer-for-CIFAR-10-Classification.git
cd Vision-Transformer-for-CIFAR-10-Classification
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS. Use `python3` to create it if necessary.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m unittest -v
python cifar_vit.py --smoke --device cpu
```

The tests and one-step smoke run use synthetic inputs without downloading CIFAR-10. Smoke outputs go to `vit_404_smoke/` and `vit_404_smoke.zip`. Their scores have no benchmark meaning.

For full training, run the following from the repository root.

```bash
python cifar_vit.py
```

The script selects CUDA when available and falls back to CPU. For NVIDIA GPUs use a [CUDA-enabled PyTorch installation](https://pytorch.org/get-started/locally/) compatible with your driver and the pinned versions. CPU training can be slow. Run `python cifar_vit.py --help` for options, including `--workers` (default 0), `--data-dir` and `--output-dir`. A shorter real-data check is available with `python cifar_vit.py --device cpu --epochs 1 --output-dir vit_404_cpu_epoch1`.

## Google Colab

Use a fresh notebook and select a GPU runtime if available. Run these cells once in order. Restart the Python session if Colab requests it after installation.

```python
!git clone https://github.com/22054204/Vision-Transformer-for-CIFAR-10-Classification.git
%cd Vision-Transformer-for-CIFAR-10-Classification
%pip install -r requirements.txt
```

```python
!python cifar_vit.py
```

Download `vit_404.zip` from the Files pane before the runtime ends. The training script has no Colab-specific imports.

## Data and evaluation

- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) labels in index order are airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.
- On first use the script downloads the 163 MiB Python archive into `data/` from the [Keras mirror](https://github.com/keras-team/keras/blob/master/keras/src/datasets/cifar10.py). Each run verifies its SHA-256 and unpacks it temporarily before torchvision reads the batches. Use a trusted local directory. Remove a corrupt archive before retrying.
- A dedicated generator seeded with 22054204 partitions the 50,000 training examples into 45,000 training and 5,000 disjoint validation images. Only training uses random horizontal flips (50%). All splits use tensor conversion and the assignment's RGB normalization with mean `(0.4914, 0.4822, 0.4465)` and standard deviation `(0.2023, 0.1994, 0.2010)`.
- Each epoch records sample-weighted training accuracy during updates and validation accuracy in evaluation mode. The first epoch with the highest validation accuracy wins. Its weights are reloaded for one pass over the separate 10,000-image test set. Seeds make the split repeatable. Different hardware, worker counts and software versions can still change training results.

## Files and outputs

[`cifar_vit.py`](cifar_vit.py) contains the model and command-line training pipeline. [`test_cifar_vit.py`](test_cifar_vit.py) checks the math, data split, gradients, metrics, checkpoints and ZIP. [`requirements.txt`](requirements.txt) pins the direct dependencies, including NumPy, scikit-learn and Matplotlib.

A successful default run writes these six files to `vit_404/` and verifies the sibling `vit_404.zip`. Reusing an output path replaces these files and the ZIP. Use a different output directory to preserve an earlier run.

| File | Contents |
| --- | --- |
| `model_404.pth` | Final-epoch model state dictionary |
| `best_404.pth` | Validation-selected state dictionary used for testing |
| `metrics_404.json` | Dataset, seed, sizes, epoch accuracies, learning rates, selected epoch and test accuracy |
| `curve_404.png` | Training and validation accuracy by epoch |
| `cm_404.png` | Test counts with true classes in rows and predictions in columns |
| `att_404.png` | Last-layer attention averaged across seven heads and the first 128 test images |
