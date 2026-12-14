"""Offline regression tests. Run with python -m unittest -v."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

import cifar_vit as vit


class Images:
    def __init__(self, size):
        self.size = size
        self.image = Image.fromarray(np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3))

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return self.transform(self.image), index % 10


class ViTTests(unittest.TestCase):
    def setUp(self):
        vit.seed_run()

    def test_patch_grid_and_config(self):
        self.assertEqual((vit.HID_raw, vit.HID, vit.N_HEAD, vit.PATCH_SZ, vit.EPOCH_RUN,
                          vit.BATCH_SZ, vit.LRATE), (176, 182, 7, 12, 11, 128, 0.0005))
        x = torch.ones(2, 3, 32, 32)
        padded = vit.pad_img_to_patch(x, 12)
        self.assertEqual(padded.shape, (2, 3, 36, 36))
        self.assertTrue(torch.equal(padded[:, :, :32, :32], x))
        self.assertEqual(padded.sum(), x.sum())
        self.assertEqual(vit.Patchify()(x).shape, (2, 9, 182))
        with self.assertRaises(ValueError):
            vit.AttBlock(176, 7)
        with self.assertRaises(ValueError):
            vit.CIFARViT_404()(torch.zeros(1, 3, 240, 240))

    def test_attention_math(self):
        block = vit.AttBlock()
        x = torch.randn(3, 10, 182)
        actual = block(x, capture=True)
        q, k, v = block.to_qkv(x).reshape(3, 10, 3, 7, 26).permute(2, 0, 3, 1, 4)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(actual, block.out(expected.transpose(1, 2).reshape_as(x)))
        att = block.snapshot
        self.assertEqual(att.shape, (3, 7, 10, 10))
        self.assertFalse(att.requires_grad)
        torch.testing.assert_close(att.sum(-1), torch.ones(3, 7, 10))
        mean = att.mean(0).mean(0)
        torch.testing.assert_close(vit.attention_map(att), (mean - mean.min()) / (mean.max() - mean.min()))
        self.assertEqual(vit.attention_map(torch.ones_like(att)).count_nonzero(), 0)

    def test_model_and_training_step(self):
        net = vit.CIFARViT_404()
        self.assertEqual(len(net.layers), 6)
        self.assertEqual(net.pos_vec.shape, (1, 400, 182))
        x = torch.randn(3, 3, 32, 32)
        logits = net(x, capture=True)
        self.assertEqual(logits.shape, (3, 10))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(net.extract_att().shape, (3, 7, 10, 10))
        self.assertTrue(all(b.att.snapshot is None for b in net.layers[:-1]))
        opt = torch.optim.Adam(net.parameters(), lr=vit.LRATE)
        before = net.patcher.map.weight.detach().clone()
        vit.train_epoch(net, [(x, torch.tensor([0, 3, 9]))], opt, "cpu")
        self.assertTrue(net.training)
        self.assertIsNone(net.extract_att())
        self.assertFalse(torch.equal(before, net.patcher.map.weight))
        for name, param in net.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum().item(), 0, name)

    def test_split_and_transforms(self):
        train, val, test = vit.split_datasets(Images(50000), Images(10000))
        self.assertEqual([len(train), len(val), len(test)], [45000, 5000, 10000])
        self.assertFalse(set(train.indices) & set(val.indices))
        self.assertEqual(set(train.indices + val.indices), set(range(50000)))
        torch.rand(11)
        self.assertEqual(val.indices, vit.split_datasets(Images(50000), Images(10000))[1].indices)
        self.assertIsNot(train.dataset, val.dataset)
        self.assertIsNot(test, val.dataset)
        for part in (val, test):
            state = torch.get_rng_state()
            torch.testing.assert_close(part[0][0], part[0][0])
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
        train.dataset.transform.transforms[0].p = 1
        torch.testing.assert_close(train[0][0], test[0][0].flip(-1))

    def test_reject_corrupt_data_before_unpacking(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "cifar-10-python.tar.gz").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "checksum"):
                vit.cifar_datasets(Path(tmp))

    def test_accuracy_includes_partial_batch(self):
        class Fixed(torch.nn.Module):
            def forward(self, x, capture=False):
                return x

        net = Fixed()
        data = TensorDataset(torch.eye(10)[:3], torch.tensor([0, 1, 9]))
        acc, yt, yp, _ = vit.evaluate(net, DataLoader(data, batch_size=2), "cpu")
        self.assertFalse(net.training)
        self.assertEqual(acc, 2 / 3)
        self.assertEqual(yt.tolist(), [0, 1, 9])
        self.assertEqual(yp.tolist(), [0, 1, 2])
        with self.assertRaises(ValueError):
            vit.evaluate(net, [], "cpu")

    def test_checkpoint_selection_and_outputs(self):
        parts = [TensorDataset(torch.randn(n, 3, 32, 32), torch.arange(n)) for n in (3, 2, 4)]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            folder.mkdir()
            (folder / "unrelated.txt").write_text("private", encoding="utf8")
            evaluate = vit.evaluate
            # A later tie and lower scores must leave epoch 1 selected.
            scores = iter([1.0, 1.0] + [0.0] * 9)

            def scored(net, loader, device, capture=False):
                if not capture:
                    self.assertIs(loader.dataset, parts[1])
                    return next(scores), None, None, None
                self.assertIs(loader.dataset, parts[2])
                self.tested = net.classifier.weight.detach().clone()
                return evaluate(net, loader, device, capture=True)

            with patch.object(vit, "evaluate", side_effect=scored) as calls:
                metrics = vit.run(parts, folder, "cpu", smoke=True)
            self.assertEqual(calls.call_count, 12)
            np.testing.assert_allclose(metrics["lr"], [5e-4] * 5 + [3.5e-4] * 5 + [2.45e-4])
            self.assertEqual(metrics["best_epoch"], 1)
            self.assertEqual(json.loads((folder / "metrics_404.json").read_text()), metrics)
            best = torch.load(folder / "best_404.pth", weights_only=True)
            final = torch.load(folder / "model_404.pth", weights_only=True)
            torch.testing.assert_close(self.tested, best["classifier.weight"])
            self.assertFalse(torch.equal(self.tested, final["classifier.weight"]))
            with ZipFile(folder.with_suffix(".zip")) as archive:
                self.assertIsNone(archive.testzip())
                self.assertCountEqual(archive.namelist(), ["model_404.pth", "best_404.pth", "att_404.png",
                                                          "curve_404.png", "cm_404.png", "metrics_404.json"])
                for name in archive.namelist():
                    self.assertEqual(archive.read(name), (folder / name).read_bytes())
                    if name.endswith(".png"):
                        with Image.open(folder / name) as image:
                            image.verify()
