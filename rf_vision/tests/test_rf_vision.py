"""Unit & integration tests for PHANTOM // Multi-Modal RF Vision Python Engine."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

from rf_vision.config import MODALITIES, NUM_KEYPOINTS, TENSOR_H, TENSOR_W
from rf_vision.drivers import (
    ESP32CSIDriver,
    NexmonCSIDriver,
    RFEnvironmentSimulator,
    TIMmWaveRadarDriver,
)
from rf_vision.dsp import (
    build_modality_tensor,
    butterworth_bandpass,
    hampel_filter,
    process_5g_mmwave,
    process_cellular_passive_radar,
    process_wifi_csi,
    tikhonov_rti_solve,
)
from rf_vision.model import RFVisionNet, export_android_weights
from rf_vision.rf_vision import build_sample, save_visualization


def test_standardized_dsp_shapes_and_bounds() -> None:
    sim = RFEnvironmentSimulator(seed=7)
    target = sim.generate_target()

    wifi = process_wifi_csi(sim.capture_wifi_csi(target))
    mm_map, mm_pts = process_5g_mmwave(sim.capture_5g_mmwave(target))
    lte = process_cellular_passive_radar(*sim.capture_cellular_iq(target, mode="lte"))
    wcdma = process_cellular_passive_radar(*sim.capture_cellular_iq(target, mode="wcdma"))

    for arr in (wifi, mm_map, lte, wcdma):
        assert arr.shape == (TENSOR_H, TENSOR_W)
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()
        assert 0.0 <= float(arr.min()) <= float(arr.max()) <= 1.0001
    assert len(mm_pts) >= 1


def test_hampel_and_butterworth_and_rti() -> None:
    # Hampel removes an artificial RF spike while preserving clean signal
    s = np.ones(25, dtype=np.float64) * -60.0
    s[12] = -10.0  # 50 dB spike
    cleaned = hampel_filter(s, window_half=3, n_sigmas=3.0)
    assert abs(cleaned[12] - (-60.0)) < 1e-6

    # Butterworth preserves 0.35 Hz breathing sinusoid and attenuates DC
    fs = 20.0
    t = np.arange(200) / fs
    sig = 10.0 + np.sin(2.0 * np.pi * 0.35 * t)
    bp = butterworth_bandpass(sig, fs=fs, low_hz=0.15, high_hz=3.5)
    assert abs(float(np.mean(bp))) < 0.25
    assert float(np.std(bp)) > 0.45

    # Tikhonov RTI produces valid 32x32 spatial occupancy map
    tx = np.array([[0.5, 0.5], [9.5, 0.5], [9.5, 9.5], [0.5, 9.5]])
    rx = np.array([5.0, 5.0])
    att = np.array([0.8, 0.2, 0.1, 0.6])
    hm = tikhonov_rti_solve(att, tx, rx)
    assert hm.shape == (32, 32)
    assert float(hm.max()) > 0.9


def test_hardware_frame_parsers() -> None:
    line = 'CSI_DATA,1,AA:BB:CC:DD:EE:FF,-52,11,0,1,[10 -20 30 -40 50 -60 70 -80]'
    csi_vec = ESP32CSIDriver.parse_csi_line(line, subcarriers=64)
    assert csi_vec is not None and csi_vec.shape == (64,)
    assert csi_vec[0] == complex(-20, 10)

    nexmon_hdr = b"\x00" * 18
    nexmon_iq = struct.pack("<8h", 1, 2, 3, 4, 5, 6, 7, 8)
    nvec = NexmonCSIDriver.parse_nexmon_payload(nexmon_hdr + nexmon_iq, subcarriers=64)
    assert nvec is not None and nvec[0] == complex(1, 2)

    lvds = np.zeros(32 * 64 * 4 * 2, dtype=np.int16).tobytes()
    cube = TIMmWaveRadarDriver.parse_lvds_adc_bytes(lvds)
    assert cube.shape == (32, 64, 4)


def test_modality_masking_and_weight_export(tmp_path: Path) -> None:
    sim = RFEnvironmentSimulator(seed=11)
    x, y_hm, y_pose, target, mm_pts = build_sample(sim)
    assert x.shape == (len(MODALITIES), TENSOR_H, TENSOR_W)

    # Partial modality tensor packing
    t_partial, m_partial = build_modality_tensor({"wifi": x[0], "lte": x[2]})
    assert t_partial.shape == (4, 32, 64)
    assert m_partial.tolist() == [1.0, 0.0, 1.0, 0.0]

    model = RFVisionNet(in_modalities=4)
    model.eval()
    xt = torch.tensor(x[None, ...])
    with torch.no_grad():
        hm_full, pose_full = model(xt)
        hm_mask1d, pose_mask1d = model(xt, modality_mask=torch.tensor([1.0, 0.0, 0.0, 0.0]))
        hm_mask2d, pose_mask2d = model(xt, modality_mask=torch.tensor([[1.0, 0.0, 1.0, 0.0]]))

    for hm, pose in ((hm_full, pose_full), (hm_mask1d, pose_mask1d), (hm_mask2d, pose_mask2d)):
        assert hm.shape == (1, 1, 32, 32)
        assert pose.shape == (1, NUM_KEYPOINTS, 2)
        assert 0.0 <= float(hm.min()) <= float(hm.max()) <= 1.0
        assert 0.0 <= float(pose.min()) <= float(pose.max()) <= 1.0

    # Export Android binary weights & verify binary header
    w_path = export_android_weights(model, tmp_path / "rf_vision_weights.bin")
    raw = w_path.read_bytes()
    assert raw[:4] == b"PHRF"
    ver, count = struct.unpack("<II", raw[4:12])
    assert ver == 1 and count == 10

    # Visualization test
    png_path = save_visualization(x, hm_full[0, 0].detach().numpy(), pose_full[0].detach().numpy() * 31.0, y_pose * 31.0, target, mm_pts, tmp_path / "out.png")
    assert png_path.exists()


def test_depth_superres_export(tmp_path: Path) -> None:
    from rf_vision.depth_superres_export import (
        PhantomDepthSuperResNet,
        export_bn_folded_weights,
        teacher_student_loss,
    )

    net = PhantomDepthSuperResNet(max_range_m=5.20)
    assert sum(p.numel() for p in net.parameters()) < 180_000
    x = torch.randn(1, 6, 32, 32)
    out = net(x)
    assert out.shape == (1, 4, 64, 64)

    gt_depth = torch.rand(1, 1, 64, 64) * 5.20
    gt_norm = torch.nn.functional.normalize(torch.randn(1, 3, 64, 64), dim=1)
    mask = torch.ones(1, 1, 64, 64)
    loss = teacher_student_loss(out, gt_depth, gt_norm, mask)
    assert float(loss.item()) > 0.0

    bin_path = export_bn_folded_weights(net, tmp_path / "phantom_depth_v6.bin")
    raw = bin_path.read_bytes()
    assert raw[:4] == b"PMD6"
    assert len(raw) < 400_000
