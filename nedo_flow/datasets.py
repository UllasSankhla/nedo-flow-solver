"""Dataset loaders for real unlabeled video (DAVIS 2017) and flow benchmarks (MPI Sintel)."""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import polars as pl
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_flo_file(path: str | Path) -> np.ndarray:
    """Read Middlebury / MPI Sintel .flo binary optical flow file -> [H, W, 2] float32."""
    with open(path, "rb") as f:
        magic = np.fromfile(f, np.float32, count=1)
        if magic.size == 0 or magic[0] != 202021.25:
            raise ValueError(f"Invalid .flo magic number in {path}: {magic}")
        w = int(np.fromfile(f, np.int32, count=1)[0])
        h = int(np.fromfile(f, np.int32, count=1)[0])
        data = np.fromfile(f, np.float32, count=2 * w * h)
    return data.reshape((h, w, 2))


def _load_rgb_tensor(path: Path) -> torch.Tensor:
    """Load RGB image as float32 tensor [3, H, W] in [0, 1]."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


class DAVISPairDataset(Dataset):
    """Unlabeled consecutive frame pairs from DAVIS 2017 (480p) for unsupervised training."""

    def __init__(
        self,
        davis_root: str | Path,
        split: str = "train",
        crop_size: int = 256,
        max_stride: int = 2,
        augment: bool = True,
    ) -> None:
        self.davis_root = Path(davis_root)
        self.crop_size = crop_size
        self.augment = augment

        img_root = self.davis_root / "JPEGImages" / "480p"
        split_file = self.davis_root / "ImageSets" / "2017" / f"{split}.txt"
        if split_file.exists():
            seq_names = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
        else:
            seq_names = sorted([p.name for p in img_root.iterdir() if p.is_dir()])

        self.pairs: List[Tuple[Path, Path]] = []
        for name in seq_names:
            seq_dir = img_root / name
            if not seq_dir.is_dir():
                continue
            frames = sorted(seq_dir.glob("*.jpg"))
            for stride in range(1, max_stride + 1):
                for i in range(len(frames) - stride):
                    self.pairs.append((frames[i], frames[i + stride]))

        if not self.pairs:
            raise RuntimeError(f"No DAVIS frame pairs found under {img_root}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        p0, p1 = self.pairs[idx]
        if self.augment and random.random() < 0.5:
            p0, p1 = p1, p0  # random temporal reversal

        img0 = _load_rgb_tensor(p0)
        img1 = _load_rgb_tensor(p1)
        _, h, w = img0.shape

        if self.crop_size > 0 and (h > self.crop_size or w > self.crop_size):
            ch = min(self.crop_size, h)
            cw = min(self.crop_size, w)
            if self.augment:
                y0 = random.randint(0, h - ch)
                x0 = random.randint(0, w - cw)
            else:
                y0 = (h - ch) // 2
                x0 = (w - cw) // 2
            img0 = img0[:, y0 : y0 + ch, x0 : x0 + cw]
            img1 = img1[:, y0 : y0 + ch, x0 : x0 + cw]

        if self.augment:
            if random.random() < 0.5:
                img0 = torch.flip(img0, dims=[2])
                img1 = torch.flip(img1, dims=[2])
            if random.random() < 0.5:
                img0 = torch.flip(img0, dims=[1])
                img1 = torch.flip(img1, dims=[1])

        return img0, img1


class SintelDataset(Dataset):
    """MPI Sintel training split (Clean or Final) with ground-truth .flo optical flow."""

    def __init__(
        self,
        sintel_root: str | Path,
        dstype: str = "clean",
        max_samples: int | None = None,
    ) -> None:
        self.sintel_root = Path(sintel_root)
        img_root = self.sintel_root / "training" / dstype
        flow_root = self.sintel_root / "training" / "flow"

        self.samples: List[Tuple[Path, Path, Path, str]] = []
        for seq_dir in sorted(img_root.iterdir()):
            if not seq_dir.is_dir():
                continue
            frames = sorted(seq_dir.glob("*.png"))
            for i in range(len(frames) - 1):
                flo_path = flow_root / seq_dir.name / (frames[i].stem + ".flo")
                if flo_path.exists():
                    self.samples.append((frames[i], frames[i + 1], flo_path, f"{seq_dir.name}/{frames[i].stem}"))

        if not self.samples:
            raise RuntimeError(f"No Sintel samples found under {img_root}")

        if max_samples is not None and len(self.samples) > max_samples:
            # Uniformly subsample across sequences for fast representative evaluation
            step = len(self.samples) / max_samples
            self.samples = [self.samples[int(i * step)] for i in range(max_samples)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
        p0, p1, pf, tag = self.samples[idx]
        img0 = _load_rgb_tensor(p0)
        img1 = _load_rgb_tensor(p1)
        flo = torch.from_numpy(read_flo_file(pf)).permute(2, 0, 1).float()
        return img0, img1, flo, tag


class ParquetFlowDataset(Dataset):
    """Fast Polars-backed reader for Sintel-Clean, Sintel-Final, and KITTI 2015 eval parquets."""

    def __init__(self, parquet_path: str | Path, max_samples: int | None = None) -> None:
        self.parquet_path = Path(parquet_path)
        lf = pl.scan_parquet(str(self.parquet_path))
        total = lf.select(pl.len()).collect().item()
        if max_samples is not None and total > max_samples:
            step = total / max_samples
            indices = [int(i * step) for i in range(max_samples)]
        else:
            indices = list(range(total))
        self.indices = indices
        # Load only the selected rows eagerly via Polars (fast & low memory)
        self.df = (
            lf.with_row_index("__idx")
            .filter(pl.col("__idx").is_in(indices))
            .collect()
        )

    def __len__(self) -> int:
        return self.df.height

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]:
        row = self.df.row(idx, named=True)
        h, w = int(row["height"]), int(row["width"])
        img0 = (
            torch.from_numpy(
                np.array(Image.open(io.BytesIO(row["image1"]["bytes"])).convert("RGB"))
            )
            .permute(2, 0, 1)
            .float()
            / 255.0
        )
        img1 = (
            torch.from_numpy(
                np.array(Image.open(io.BytesIO(row["image2"]["bytes"])).convert("RGB"))
            )
            .permute(2, 0, 1)
            .float()
            / 255.0
        )
        raw = np.frombuffer(row["flow"], dtype=np.float16).astype(np.float32).copy()
        flow = torch.from_numpy(raw.reshape(h, w, 2)).permute(2, 0, 1)
        valid_np = np.array(Image.open(io.BytesIO(row["valid"]["bytes"])))
        valid = torch.from_numpy((valid_np > 0).astype(np.float32)).unsqueeze(0)
        tag = f"{row['dataset']}_{idx:04d}"
        return img0, img1, flow, valid, tag

