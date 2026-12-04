from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF
from torchvision.models import ResNet50_Weights, resnet50


@dataclass
class GlyphRecord:
    """Metadata linking an embedding row index back to a detected glyph."""
    index: int
    glyph_id: str
    image_path: str
    source_inscription: str | None = None
    bbox: list[int] | None = None  # [x1, y1, x2, y2]


class SquarePad:
    """Pads a PIL image to a 1:1 aspect ratio so glyph strokes are not distorted."""

    def __init__(self, fill: int = 0) -> None:
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        w, h = image.size
        max_side = max(w, h)
        pad_left = (max_side - w) // 2
        pad_top = (max_side - h) // 2
        pad_right = max_side - w - pad_left
        pad_bottom = max_side - h - pad_top
        return TF.pad(
            image,
            padding=[pad_left, pad_top, pad_right, pad_bottom],
            fill=self.fill,
            padding_mode="constant",
        )


class GlyphCropDataset(Dataset):
    """Dataset for batch-loading cropped glyph images from disk."""

    SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

    def __init__(self, image_paths: Sequence[Path], transform: T.Compose) -> None:
        self.image_paths = list(image_paths)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        path = self.image_paths[idx]
        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
        return self.transform(rgb_img), str(path)


class ResNet50GlyphExtractor:
    """Extracts L2-normalized 2048-D feature embeddings from detected glyph images."""

    EMBEDDING_DIM = 2048

    def __init__(
        self,
        device: str | None = None,
        pad_fill: int = 0,
        preserve_aspect_ratio: bool = True,
    ) -> None:
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Load pretrained ResNet50 and strip the 1000-class head
        weights = ResNet50_Weights.DEFAULT
        backbone = resnet50(weights=weights)
        backbone.fc = nn.Identity()
        self.model = backbone.to(self.device).eval()

        # Build preprocessing pipeline aligned with ImageNet statistics
        preprocess_steps: list[object] = []
        if preserve_aspect_ratio:
            preprocess_steps.append(SquarePad(fill=pad_fill))
        preprocess_steps.extend(
            [
                T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.transform = T.Compose(preprocess_steps)

    @torch.inference_mode()
    def extract_from_pil(
        self,
        images: Sequence[Image.Image],
        normalize: bool = True,
    ) -> np.ndarray:
        """Generates (N, 2048) embeddings from a list of in-memory PIL glyph crops."""
        if not images:
            return np.empty((0, self.EMBEDDING_DIM), dtype=np.float32)

        tensors = torch.stack([self.transform(img.convert("RGB")) for img in images])
        tensors = tensors.to(self.device, non_blocking=True)

        features = self.model(tensors)
        if normalize:
            features = F.normalize(features, p=2, dim=1, eps=1e-12)

        return features.cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def extract_from_arrays(
        self,
        crops: Sequence[np.ndarray],
        is_bgr: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        """Generates (N, 2048) embeddings directly from OpenCV/NumPy image crops."""
        pil_images: list[Image.Image] = []
        for crop in crops:
            arr = crop[..., ::-1] if (is_bgr and crop.ndim == 3) else crop
            pil_images.append(Image.fromarray(arr.astype(np.uint8)))
        return self.extract_from_pil(pil_images, normalize=normalize)

    @torch.inference_mode()
    def extract_from_directory(
        self,
        glyph_dir: str | Path,
        batch_size: int = 32,
        num_workers: int = 2,
        normalize: bool = True,
    ) -> tuple[np.ndarray, list[GlyphRecord]]:
        """Scans a directory of glyph crops and returns (embeddings, metadata_records)."""
        root = Path(glyph_dir)
        image_paths = sorted(
            p for p in root.rglob("*") if p.suffix.lower() in GlyphCropDataset.SUPPORTED_EXTS
        )

        if not image_paths:
            return np.empty((0, self.EMBEDDING_DIM), dtype=np.float32), []

        dataset = GlyphCropDataset(image_paths, transform=self.transform)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
        )

        all_embeddings: list[np.ndarray] = []
        records: list[GlyphRecord] = []

        for batch_tensors, batch_paths in loader:
            batch_tensors = batch_tensors.to(self.device, non_blocking=True)
            feats = self.model(batch_tensors)
            if normalize:
                feats = F.normalize(feats, p=2, dim=1, eps=1e-12)

            all_embeddings.append(feats.cpu().numpy().astype(np.float32))

            for path_str in batch_paths:
                p = Path(path_str)
                records.append(
                    GlyphRecord(
                        index=len(records),
                        glyph_id=p.stem,
                        image_path=str(p),
                    )
                )

        embeddings = np.vstack(all_embeddings)
        return embeddings, records

    @staticmethod
    def save_artifacts(
        embeddings: np.ndarray,
        records: Sequence[GlyphRecord],
        output_dir: str | Path,
    ) -> tuple[Path, Path]:
        """Persists L2-normalized vectors (.npy) and index mapping (.json)."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        emb_path = out / "glyph_embeddings.npy"
        meta_path = out / "glyph_metadata.json"

        np.save(emb_path, embeddings)
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in records], f, indent=2)

        return emb_path, meta_path

    @staticmethod
    def top_k_similar(
        query_vector: np.ndarray,
        gallery_embeddings: np.ndarray,
        k: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes cosine similarity against L2-normalized gallery vectors."""
        q = query_vector.reshape(1, -1)
        q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        scores = (gallery_embeddings @ q_norm.T).squeeze(axis=1)

        k = min(k, len(scores))
        top_indices = np.argsort(scores)[::-1][:k]
        return top_indices, scores[top_indices]