"""PyTorch Multi-Modal RF-to-Vision Fusion Network + Compact Android Weight Exporter.

Standardized Input:
    x:             (Batch, 4, 32, 64) float32  [Wi-Fi CSI, 5G mmWave, LTE CAF, WCDMA CAF]
    modality_mask: Optional (4,) or (Batch, 4) binary mask allowing any sensor subset.
Outputs:
    heatmap:       (Batch, 1, 32, 32) spatial occupancy probability in [0, 1]
    keypoints:     (Batch, 17, 2)     normalized COCO-17 human skeleton coordinates in [0, 1]
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import NUM_KEYPOINTS


class RFVisionNet(nn.Module):
    """Modality-masked convolutional encoder with dual Spatial Heatmap + COCO-17 Pose heads."""

    def __init__(self, in_modalities: int = 4):
        super().__init__()
        self.in_modalities = in_modalities

        self.encoder = nn.Sequential(
            nn.Conv2d(in_modalities, 16, kernel_size=3, stride=2, padding=1),  # -> (16, 16, 32)
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),             # -> (32, 8, 16)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),             # -> (64, 4, 8)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # Decoder Branch A: 2D Spatial Occupancy Heatmap (32x32)
        self.heatmap_decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),           # -> (32, 8, 16)
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),           # -> (16, 16, 32)
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, kernel_size=(4, 3), stride=(2, 1), padding=1),  # -> (1, 32, 32)
            nn.Sigmoid(),
        )

        # Decoder Branch B: 17-Keypoint Human Pose Regressor (17 x 2)
        self.pose_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, NUM_KEYPOINTS * 2),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x: torch.Tensor,
        modality_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if modality_mask is not None:
            if modality_mask.ndim == 1:
                m = modality_mask.to(device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
            else:
                m = modality_mask.to(device=x.device, dtype=x.dtype).view(x.shape[0], -1, 1, 1)
            active_ratio = torch.clamp(m.mean(dim=1, keepdim=True), min=1.0 / self.in_modalities)
            x = (x * m) / active_ratio

        latent = self.encoder(x)
        heatmap = self.heatmap_decoder(latent)
        keypoints = self.pose_head(latent).view(-1, NUM_KEYPOINTS, 2)
        return heatmap, keypoints


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[np.ndarray, np.ndarray]:
    """Fold BatchNorm2d parameters into Conv2d weights/bias for fast mobile inference."""
    w = conv.weight.detach().cpu().numpy().astype(np.float32)
    b = (
        conv.bias.detach().cpu().numpy().astype(np.float32)
        if conv.bias is not None
        else np.zeros(w.shape[0], dtype=np.float32)
    )
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)
    inv_std = gamma / np.sqrt(var + bn.eps)

    w_folded = w * inv_std[:, None, None, None]
    b_folded = (b - mean) * inv_std + beta
    return w_folded.astype(np.float32), b_folded.astype(np.float32)


def export_android_weights(model: RFVisionNet, out_path: Path) -> Path:
    """Export BatchNorm-folded encoder + pose_head weights to a compact binary checkpoint
    consumed directly by Android `RfNeuralPrior.kt` (100% offline, zero native .so bloat).

    Binary layout (`PHRF` magic, little-endian float32):
      - 4B magic `PHRF`, uint32 version=1, uint32 num_tensors
      - Per tensor: uint32 ndim, uint32[ndim] shape, float32[prod(shape)] data
    """
    model.eval()
    c1_w, c1_b = _fold_conv_bn(model.encoder[0], model.encoder[1])  # type: ignore[arg-type]
    c2_w, c2_b = _fold_conv_bn(model.encoder[3], model.encoder[4])  # type: ignore[arg-type]
    c3_w, c3_b = _fold_conv_bn(model.encoder[6], model.encoder[7])  # type: ignore[arg-type]

    fc1_w = model.pose_head[2].weight.detach().cpu().numpy().astype(np.float32)  # type: ignore[union-attr]
    fc1_b = model.pose_head[2].bias.detach().cpu().numpy().astype(np.float32)    # type: ignore[union-attr]
    fc2_w = model.pose_head[4].weight.detach().cpu().numpy().astype(np.float32)  # type: ignore[union-attr]
    fc2_b = model.pose_head[4].bias.detach().cpu().numpy().astype(np.float32)    # type: ignore[union-attr]

    tensors = [c1_w, c1_b, c2_w, c2_b, c3_w, c3_b, fc1_w, fc1_b, fc2_w, fc2_b]
    buf = bytearray()
    buf.extend(b"PHRF")
    buf.extend(struct.pack("<II", 1, len(tensors)))
    for t in tensors:
        arr = np.ascontiguousarray(t, dtype="<f4")
        buf.extend(struct.pack("<I", arr.ndim))
        for d in arr.shape:
            buf.extend(struct.pack("<I", d))
        buf.extend(arr.tobytes())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    return out_path
