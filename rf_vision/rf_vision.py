#!/usr/bin/env python3
"""PHANTOM // Unified Multi-Modal RF Vision Training, Inference, Benchmarking & Export CLI.

Quick start (runs out-of-the-box in Physics Simulation Mode):
    python -m rf_vision.rf_vision --samples 192 --epochs 60 --export-android
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .config import COCO17_EDGES, HEATMAP_GRID, MODALITIES
from .drivers import RFEnvironmentSimulator, TargetState
from .dsp import (
    build_modality_tensor,
    process_5g_mmwave,
    process_cellular_passive_radar,
    process_wifi_csi,
)
from .model import RFVisionNet, export_android_weights


def make_ground_truth(
    target: TargetState,
    room_size: tuple[float, float] = (10.0, 10.0),
    grid: int = HEATMAP_GRID,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 2D Gaussian occupancy heatmap + gait-articulated COCO-17 skeleton."""
    gx, gy = np.meshgrid(np.linspace(0.0, room_size[0], grid), np.linspace(0.0, room_size[1], grid))
    heatmap = np.exp(-((gx - target.x) ** 2 + (gy - target.y) ** 2) / (2.0 * 0.85 ** 2))

    cx, cy = target.x / room_size[0], target.y / room_size[1]
    speed = math.hypot(target.vx, target.vy)
    stride = 0.025 * min(1.5, speed) * math.sin(target.gait_phase)
    arm_swing = 0.022 * min(1.5, speed) * math.sin(target.gait_phase + math.pi)
    breath = 0.004 * math.sin(target.breath_phase)
    lean_x = 0.012 * np.clip(target.vx, -1.5, 1.5)

    offsets = np.array([
        [lean_x * 1.1, 0.085 + breath],                              # 0: nose
        [lean_x - 0.010, 0.094 + breath],                            # 1: left_eye
        [lean_x + 0.010, 0.094 + breath],                            # 2: right_eye
        [lean_x - 0.020, 0.085 + breath],                            # 3: left_ear
        [lean_x + 0.020, 0.085 + breath],                            # 4: right_ear
        [lean_x * 0.6 - 0.042, 0.042 + breath],                      # 5: left_shoulder
        [lean_x * 0.6 + 0.042, 0.042 + breath],                      # 6: right_shoulder
        [-0.062 + arm_swing * 0.6, 0.002 + abs(arm_swing) * 0.3],    # 7: left_elbow
        [+0.062 - arm_swing * 0.6, 0.002 + abs(arm_swing) * 0.3],    # 8: right_elbow
        [-0.072 + arm_swing, -0.040 + abs(arm_swing) * 0.5],         # 9: left_wrist
        [+0.072 - arm_swing, -0.040 + abs(arm_swing) * 0.5],         # 10: right_wrist
        [-0.030, -0.030],                                            # 11: left_hip
        [+0.030, -0.030],                                            # 12: right_hip
        [-0.032 + stride * 0.6, -0.082 + max(0.0, stride) * 0.4],    # 13: left_knee
        [+0.032 - stride * 0.6, -0.082 + max(0.0, -stride) * 0.4],   # 14: right_knee
        [-0.032 + stride, -0.132 + max(0.0, stride) * 0.5],          # 15: left_ankle
        [+0.032 - stride, -0.132 + max(0.0, -stride) * 0.5],         # 16: right_ankle
    ], dtype=np.float32)

    keypoints = np.clip(np.array([cx, cy], dtype=np.float32) + offsets, 0.0, 1.0)
    return heatmap.astype(np.float32), keypoints


def build_sample(sim: RFEnvironmentSimulator) -> tuple[np.ndarray, np.ndarray, np.ndarray, TargetState, list]:
    """Generate one synchronized 4-modality RF frame + spatial ground truth."""
    target = sim.generate_target()
    wifi_map = process_wifi_csi(sim.capture_wifi_csi(target))
    mm_map, mm_pts = process_5g_mmwave(sim.capture_5g_mmwave(target))
    lte_map = process_cellular_passive_radar(*sim.capture_cellular_iq(target, mode="lte"))
    wcdma_map = process_cellular_passive_radar(*sim.capture_cellular_iq(target, mode="wcdma"))

    fused_tensor, _ = build_modality_tensor({
        "wifi": wifi_map,
        "5g_mm": mm_map,
        "lte": lte_map,
        "wcdma": wcdma_map,
    })
    gt_heatmap, gt_pose = make_ground_truth(target)
    return fused_tensor, gt_heatmap[None, :, :], gt_pose, target, mm_pts


def _colormap_lut(kind: str = "phantom") -> np.ndarray:
    """256x3 uint8 spectral LUTs (obsidian->violet->cyan->amber or viridis)."""
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    if kind == "viridis":
        stops = np.array([
            [0.00, 10, 12, 28],
            [0.25, 48, 28, 102],
            [0.50, 26, 120, 146],
            [0.75, 58, 198, 134],
            [1.00, 245, 232, 62],
        ], dtype=np.float32)
    else:  # PHANTOM bioluminescent obsidian -> bruised violet -> phosphor cyan -> white-amber
        stops = np.array([
            [0.00, 3, 4, 6],
            [0.28, 62, 22, 118],
            [0.58, 0, 212, 255],
            [0.84, 170, 245, 255],
            [1.00, 255, 210, 130],
        ], dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(t, stops[:, 0], stops[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


def save_visualization(
    test_x: np.ndarray,
    pred_hm: np.ndarray,
    pred_pose_px: np.ndarray,
    gt_pose_px: np.ndarray,
    target: TargetState,
    mm_pts: list,
    out_path: Path,
) -> Path:
    """Render a crisp 5-panel RF Vision diagnostic sheet (matplotlib or Pillow fallback)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    titles = [
        "1. Wi-Fi CSI (Doppler-Subcarrier)",
        "2. 5G mmWave (Range-Doppler)",
        "3. LTE Passive Radar (20MHz CAF)",
        "4. WCDMA Passive (5MHz CAF)",
        "5. Fused RF Vision (Heatmap + COCO-17)",
    ]
    try:
        import matplotlib  # type: ignore[import-not-found]
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]

        fig, axes = plt.subplots(1, 5, figsize=(18.5, 3.9), facecolor="#040507")
        for i in range(4):
            axes[i].imshow(test_x[i], aspect="auto", origin="lower", cmap="viridis")
            axes[i].set_title(titles[i], fontsize=8.5, color="#B8F7FF")
            axes[i].axis("off")

        axes[4].imshow(pred_hm, origin="lower", cmap="inferno")
        for a, b in COCO17_EDGES:
            axes[4].plot(
                [pred_pose_px[a, 0], pred_pose_px[b, 0]],
                [pred_pose_px[a, 1], pred_pose_px[b, 1]],
                color="#00F0FF", linewidth=1.3, alpha=0.9,
            )
        axes[4].scatter(pred_pose_px[:, 0], pred_pose_px[:, 1], c="#E8FFFF", s=14, zorder=4)
        axes[4].set_title(titles[4], fontsize=8.5, color="#00F0FF")
        axes[4].axis("off")
        fig.suptitle(
            f"PHANTOM // Multi-Modal ISAC RF Vision  |  Target ({target.x:.2f}m, {target.y:.2f}m)  |  mmWave CFAR={len(mm_pts)}",
            color="#D0FAFF", fontsize=10.5,
        )
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, facecolor="#040507")
        plt.close(fig)
        return out_path
    except Exception:
        pass

    # Zero-dependency Pillow high-DPI fallback renderer
    from PIL import Image, ImageDraw

    panel_w, panel_h = 320, 260
    pad, header_h, title_h = 18, 48, 28
    canvas_w = pad * 6 + panel_w * 5
    canvas_h = header_h + title_h + panel_h + pad * 2
    img = Image.new("RGB", (canvas_w, canvas_h), (4, 5, 8))
    draw = ImageDraw.Draw(img)

    draw.text(
        (pad, 14),
        f"PHANTOM // MULTI-MODAL ISAC RF VISION   |   TRUE TARGET: ({target.x:.2f}m, {target.y:.2f}m)   |   "
        f"VRAD: {target.v:+.2f} m/s   |   mmWave CFAR DETECTIONS: {len(mm_pts)}",
        fill=(0, 238, 255),
    )

    lut_v = _colormap_lut("viridis")
    lut_p = _colormap_lut("phantom")

    for idx in range(5):
        x0 = pad + idx * (panel_w + pad)
        y0 = header_h + title_h
        draw.text((x0, header_h + 6), titles[idx], fill=(180, 244, 255) if idx < 4 else (255, 214, 140))

        data = test_x[idx] if idx < 4 else (pred_hm / (float(np.max(pred_hm)) + 1e-6))
        lut = lut_v if idx < 4 else lut_p
        # Flip vertically so origin="lower" matches physical coordinates
        norm_idx = np.clip((np.flipud(data) * 255.0).astype(np.int32), 0, 255)
        rgb = lut[norm_idx]
        panel_img = Image.fromarray(rgb, mode="RGB").resize((panel_w, panel_h), Image.Resampling.BILINEAR)
        img.paste(panel_img, (x0, y0))
        draw.rectangle([x0 - 1, y0 - 1, x0 + panel_w, y0 + panel_h], outline=(28, 70, 88), width=1)

        if idx == 4:
            # Draw subtle ground-truth crosshair & glowing predicted COCO-17 skeleton
            def to_px(pt: np.ndarray) -> tuple[float, float]:
                px = x0 + (float(pt[0]) / 31.0) * panel_w
                py = y0 + (1.0 - float(pt[1]) / 31.0) * panel_h
                return px, py

            gx, gy = to_px(np.mean(gt_pose_px, axis=0))
            draw.line([(gx - 8, gy), (gx + 8, gy)], fill=(255, 165, 80), width=1)
            draw.line([(gx, gy - 8), (gx, gy + 8)], fill=(255, 165, 80), width=1)

            for a, b in COCO17_EDGES:
                p1 = to_px(pred_pose_px[a])
                p2 = to_px(pred_pose_px[b])
                draw.line([p1, p2], fill=(0, 240, 255), width=2)
            for j in range(pred_pose_px.shape[0]):
                px, py = to_px(pred_pose_px[j])
                r = 3 if j == 0 else 2
                draw.ellipse([px - r, py - r, px + r, py + r], fill=(235, 255, 255), outline=(0, 210, 255))

    img.save(out_path, format="PNG")
    return out_path


def train_and_evaluate(
    n_samples: int = 160,
    epochs: int = 55,
    lr: float = 3e-3,
    seed: int = 42,
    export_android: Path | None = None,
    export_onnx: Path | None = None,
    output_png: Path = Path("rf_vision_output.png"),
) -> dict[str, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    sim = RFEnvironmentSimulator(seed=seed)
    model = RFVisionNet(in_modalities=len(MODALITIES))
    optimizer = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    t0 = time.perf_counter()
    print(f"[1/4] Generating {n_samples} synchronized 4-modality RF frames (Wi-Fi CSI + 5G mmWave + LTE + WCDMA)...")
    X_list, Y_hm_list, Y_pose_list = [], [], []
    for _ in range(n_samples):
        x, y_hm, y_pose, _, _ = build_sample(sim)
        X_list.append(x)
        Y_hm_list.append(y_hm)
        Y_pose_list.append(y_pose)
    gen_ms = (time.perf_counter() - t0) * 1000.0 / n_samples

    X = torch.tensor(np.array(X_list), dtype=torch.float32)
    Y_hm = torch.tensor(np.array(Y_hm_list), dtype=torch.float32)
    Y_pose = torch.tensor(np.array(Y_pose_list), dtype=torch.float32)

    split = max(16, int(n_samples * 0.85))
    X_tr, Y_hm_tr, Y_pose_tr = X[:split], Y_hm[:split], Y_pose[:split]
    X_val, Y_hm_val, Y_pose_val = X[split:], Y_hm[split:], Y_pose[split:]

    print(f"[2/4] Training Unified RFVisionNet ({epochs} epochs, modality-drop resilient, DSP={gen_ms:.2f} ms/frame)...")
    model.train()
    final_train_loss = 0.0
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        # Per-sample modality drop mask for sensor-failure resilience
        mask = (torch.rand(X_tr.shape[0], len(MODALITIES)) > 0.20).float()
        empty_rows = mask.sum(dim=1) == 0
        mask[empty_rows, 0] = 1.0

        pred_hm, pred_pose = model(X_tr, modality_mask=mask)
        # Weight Gaussian peak pixels higher so sparse 32x32 thermal hotspots sharpen cleanly
        hm_weight = 1.0 + 12.0 * Y_hm_tr
        hm_loss = torch.mean(hm_weight * (pred_hm - Y_hm_tr) ** 2)
        loss = 6.0 * hm_loss + 2.5 * loss_fn(pred_pose, Y_pose_tr)
        loss.backward()
        optimizer.step()
        final_train_loss = float(loss.item())
        if epoch == 1 or epoch % 15 == 0 or epoch == epochs:
            print(f"      Epoch {epoch:03d}/{epochs} | Fusion Loss: {final_train_loss:.5f}")

    model.eval()
    with torch.no_grad():
        val_hm, val_pose = model(X_val)
        val_loss = float((loss_fn(val_hm, Y_hm_val) + 2.5 * loss_fn(val_pose, Y_pose_val)).item())
        # Verify single-sensor modality masking (Wi-Fi only)
        wifi_only_mask = torch.tensor([1.0, 0.0, 0.0, 0.0])
        w_hm, w_pose = model(X_val, modality_mask=wifi_only_mask)
        wifi_only_loss = float((loss_fn(w_hm, Y_hm_val) + 2.5 * loss_fn(w_pose, Y_pose_val)).item())

    # Fresh live inference frame
    test_x, gt_hm, gt_pose, target, mm_pts = build_sample(sim)
    t_inf = time.perf_counter()
    with torch.no_grad():
        pred_hm_t, pred_pose_t = model(torch.tensor(test_x[None, ...]))
    inf_ms = (time.perf_counter() - t_inf) * 1000.0
    pred_hm = pred_hm_t[0, 0].numpy()
    pred_pose_px = pred_pose_t[0].numpy() * 31.0
    gt_pose_px = gt_pose * 31.0

    pose_err_m = float(np.mean(np.linalg.norm((pred_pose_t[0].numpy() - gt_pose) * 10.0, axis=1)))
    print(
        f"[3/4] Validation Complete | Val Loss: {val_loss:.5f} | Wi-Fi-Only Mask Loss: {wifi_only_loss:.5f} "
        f"| Mean Pose Err: {pose_err_m:.2f}m | Inference: {inf_ms:.2f} ms | mmWave CFAR: {len(mm_pts)}"
    )

    save_visualization(test_x, pred_hm, pred_pose_px, gt_pose_px, target, mm_pts, output_png)
    print(f"[4/4] Saved 5-panel visualization to {output_png}")

    if export_android is not None:
        export_android_weights(model, export_android)
        print(f"      Exported BatchNorm-folded Android neural weights -> {export_android} ({export_android.stat().st_size / 1024:.1f} KB)")

    if export_onnx is not None:
        export_onnx.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.zeros(1, len(MODALITIES), 32, 64, dtype=torch.float32)
        try:
            torch.onnx.export(
                model,
                (dummy,),
                str(export_onnx),
                input_names=["rf_modalities"],
                output_names=["heatmap", "keypoints"],
                opset_version=18,
                dynamo=True,
            )
            print(f"      Exported ONNX model -> {export_onnx} ({export_onnx.stat().st_size / 1024:.1f} KB)")
        except Exception as exc:
            print(f"      Skipped optional ONNX export on this host ({type(exc).__name__}: {exc})")

    return {
        "train_loss": final_train_loss,
        "val_loss": val_loss,
        "wifi_only_loss": wifi_only_loss,
        "pose_err_m": pose_err_m,
        "dsp_ms_per_frame": gen_ms,
        "inference_ms": inf_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PHANTOM // Multi-Modal ISAC RF Vision Engine")
    parser.add_argument("--samples", type=int, default=160, help="Synthetic training+val samples")
    parser.add_argument("--epochs", type=int, default=55, help="Training epochs")
    parser.add_argument("--lr", type=float, default=3e-3, help="Adam learning rate")
    parser.add_argument("--output-png", type=Path, default=Path("rf_vision_output.png"))
    parser.add_argument("--export-android", type=Path, default=None, help="Output path for Android weights .bin")
    parser.add_argument("--export-onnx", type=Path, default=None, help="Optional ONNX export path")
    args = parser.parse_args()

    train_and_evaluate(
        n_samples=args.samples,
        epochs=args.epochs,
        lr=args.lr,
        export_android=args.export_android,
        export_onnx=args.export_onnx,
        output_png=args.output_png,
    )


if __name__ == "__main__":
    main()
