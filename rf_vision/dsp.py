"""Vectorized RF Signal Processing (DSP) & Radio Tomographic Imaging (RTI) kernels.

All modality pipelines emit a standardized (32, 64) float32 tensor normalized to [0, 1],
enabling modular multi-sensor fusion and arbitrary modality masking.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from .config import HEATMAP_GRID, MODALITIES, TENSOR_H, TENSOR_W


def normalize_map(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize a 2D feature map to float32 [0, 1] safely."""
    arr = np.asarray(arr, dtype=np.float32)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    span = hi - lo
    if span < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo) / (span + 1e-8)


def _resize_to_standard(arr: np.ndarray, out_h: int = TENSOR_H, out_w: int = TENSOR_W) -> np.ndarray:
    """Bilinear resize to guarantee the standardized (32, 64) modality tensor shape."""
    if arr.shape == (out_h, out_w):
        return arr.astype(np.float32, copy=False)
    zoom_factors = (out_h / arr.shape[0], out_w / arr.shape[1])
    return ndimage.zoom(arr.astype(np.float32), zoom_factors, order=1)


def hampel_filter(series: np.ndarray, window_half: int = 3, n_sigmas: float = 3.0) -> np.ndarray:
    """Hampel outlier filter using rolling median and MAD (1.4826 Gaussian consistency scale)."""
    x = np.asarray(series, dtype=np.float64).copy()
    n = x.shape[0]
    if n < 2 * window_half + 1:
        return x
    out = x.copy()
    for i in range(n):
        lo = max(0, i - window_half)
        hi = min(n, i + window_half + 1)
        win = x[lo:hi]
        med = float(np.median(win))
        mad = 1.4826 * float(np.median(np.abs(win - med)))
        # Floor MAD slightly so quantized/constant RSSI baselines still reject extreme spikes
        threshold = max(n_sigmas * mad, 1e-3)
        if abs(x[i] - med) > threshold:
            out[i] = med
    return out


def butterworth_bandpass(
    series: np.ndarray,
    fs: float,
    low_hz: float = 0.15,
    high_hz: float = 3.5,
    order: int = 2,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass isolating human gait & breathing micro-Doppler."""
    x = np.asarray(series, dtype=np.float64)
    nyq = 0.5 * fs
    lo = float(np.clip(low_hz / nyq, 1e-4, 0.95))
    hi = float(np.clip(high_hz / nyq, lo + 1e-3, 0.99))
    sos = signal.butter(order, [lo, hi], btype="bandpass", output="sos")
    if x.shape[0] < 3 * (2 * order + 1):
        return signal.sosfilt(sos, x)
    return signal.sosfiltfilt(sos, x)


def process_wifi_csi(csi_cube: np.ndarray) -> np.ndarray:
    """Extract background-subtracted Doppler-Subcarrier feature map (32, 64).

    Parameters
    ----------
    csi_cube : np.ndarray
        Complex CSI array of shape (packets, subcarriers, antennas).
    """
    cube = np.asarray(csi_cube, dtype=np.complex64)
    if cube.ndim == 2:
        cube = cube[:, :, None]

    # 1. Static room clutter removal (temporal mean subtraction per subcarrier/antenna)
    dynamic_csi = cube - np.mean(cube, axis=0, keepdims=True)

    # 2. Hanning-windowed Doppler FFT along slow-time (packet) axis
    window = np.hanning(dynamic_csi.shape[0]).astype(np.float32)[:, None, None]
    doppler_spec = np.fft.fftshift(np.fft.fft(dynamic_csi * window, axis=0), axes=0)

    # 3. Non-coherent antenna combining + log compression
    feature_map = np.mean(np.abs(doppler_spec), axis=2)
    return normalize_map(np.log1p(_resize_to_standard(feature_map)))


def _cancel_dsi_eca(s_ref: np.ndarray, s_surv: np.ndarray, num_taps: int = 3) -> np.ndarray:
    """Extensive Cancellation Algorithm (ECA): multi-lag least-squares DSI/clutter removal."""
    n = s_ref.shape[0]
    k = max(1, min(num_taps, n // 8))
    X = np.empty((n, k), dtype=np.complex128)
    for lag in range(k):
        if lag == 0:
            X[:, lag] = s_ref
        else:
            X[:lag, lag] = 0.0
            X[lag:, lag] = s_ref[:-lag]
    gram = X.conj().T @ X + 1e-10 * np.eye(k, dtype=np.complex128)
    rhs = X.conj().T @ s_surv
    weights = np.linalg.solve(gram, rhs)
    return s_surv - X @ weights


def process_cellular_passive_radar(
    s_ref: np.ndarray,
    s_surv: np.ndarray,
    fs: float,
    n_doppler: int = TENSOR_H,
    n_range: int = TENSOR_W,
    max_doppler_hz: float = 150.0,
    eca_taps: int = 3,
) -> np.ndarray:
    """Vectorized Cross-Ambiguity Function (CAF) for LTE / WCDMA / Sub-6 5G Passive Radar.

    Performs multi-tap ECA Direct-Signal Interference (DSI) suppression followed by
    batched FFT cross-correlation across all Doppler bins simultaneously.
    """
    s_ref = np.asarray(s_ref, dtype=np.complex128)
    s_surv = np.asarray(s_surv, dtype=np.complex128)
    n = s_ref.shape[0]

    # 1. Multi-tap ECA DSI & zero-Doppler multipath cancellation
    s_clean = _cancel_dsi_eca(s_ref, s_surv, num_taps=eca_taps)

    # 2. Vectorized batched FFT Cross-Ambiguity Function over 100 ms effective CPI
    t_cpi = np.linspace(0.0, 0.10, n, dtype=np.float64)
    doppler_freqs = np.linspace(-max_doppler_hz, max_doppler_hz, n_doppler, dtype=np.float64)
    win = np.hanning(n).astype(np.float64)

    fft_surv = np.fft.fft(s_clean * win)
    phase_matrix = np.exp(1j * 2.0 * np.pi * np.outer(doppler_freqs, t_cpi))
    ref_shifted = phase_matrix * (s_ref * win)[None, :]
    fft_ref = np.fft.fft(ref_shifted, axis=1)

    corr = np.fft.ifft(fft_surv[None, :] * np.conj(fft_ref), axis=1)
    caf = np.abs(corr[:, :n_range]).astype(np.float32)
    return normalize_map(np.log1p(_resize_to_standard(caf, n_doppler, n_range)))


def ca_cfar_2d(
    power_map: np.ndarray,
    guard: int = 1,
    train: int = 3,
    threshold_scale: float = 3.8,
) -> np.ndarray:
    """True 2D Cell-Averaging CFAR excluding guard cells and CUT from noise estimate."""
    outer_r = guard + train
    size = 2 * outer_r + 1
    kernel = np.ones((size, size), dtype=np.float64)
    g0 = outer_r - guard
    g1 = outer_r + guard + 1
    kernel[g0:g1, g0:g1] = 0.0
    kernel /= np.sum(kernel)

    noise_floor = ndimage.convolve(power_map.astype(np.float64), kernel, mode="reflect")
    return power_map > (noise_floor * threshold_scale)


def process_5g_mmwave(
    radar_cube: np.ndarray,
    cfar_scale: float = 3.8,
    max_points: int = 16,
) -> tuple[np.ndarray, list[tuple[int, int, float, float]]]:
    """2D Range-Doppler FFT + Guard-Excluded 2D CA-CFAR + Azimuth Angle FFT.

    Returns
    -------
    rd_map : np.ndarray
        Standardized (32, 64) normalized Range-Doppler log-intensity map.
    points : list of (range_bin, doppler_bin, azimuth_rad, snr_db)
        Detected point-cloud targets sorted by descending SNR.
    """
    cube = np.asarray(radar_cube, dtype=np.complex64)
    if cube.ndim == 2:
        cube = cube[:, :, None]

    win_r = np.hanning(cube.shape[1]).astype(np.float32)[None, :, None]
    win_d = np.hanning(cube.shape[0]).astype(np.float32)[:, None, None]

    range_fft = np.fft.fft(cube * win_r, axis=1)
    rd_cube = np.fft.fftshift(np.fft.fft(range_fft * win_d, axis=0), axes=0)
    rd_power = np.mean(np.abs(rd_cube) ** 2, axis=2)

    detections = ca_cfar_2d(rd_power, guard=1, train=3, threshold_scale=cfar_scale)
    median_floor = float(np.median(rd_power)) + 1e-12

    det_indices = np.argwhere(detections)
    if det_indices.size > 0:
        powers = rd_power[det_indices[:, 0], det_indices[:, 1]]
        order = np.argsort(powers)[::-1][:max_points]
        det_indices = det_indices[order]

    points: list[tuple[int, int, float, float]] = []
    for d_idx, r_idx in det_indices:
        ang_fft = np.fft.fftshift(np.fft.fft(rd_cube[d_idx, r_idx, :], n=64))
        az_bin = int(np.argmax(np.abs(ang_fft)))
        az_rad = float(np.arcsin(np.clip((az_bin - 32) / 32.0, -1.0, 1.0)))
        snr_db = float(10.0 * np.log10((rd_power[d_idx, r_idx] + 1e-12) / median_floor))
        points.append((int(r_idx), int(d_idx), az_rad, snr_db))

    rd_map = normalize_map(np.log1p(_resize_to_standard(rd_power)))
    return rd_map, points


def tikhonov_rti_solve(
    link_attenuations: np.ndarray,
    tx_coords: np.ndarray,
    rx_coord: np.ndarray,
    room_size: tuple[float, float] = (10.0, 10.0),
    grid: int = HEATMAP_GRID,
    excess_path_m: float = 0.85,
    reg_lambda: float = 0.35,
) -> np.ndarray:
    """Tikhonov-regularized Radio Tomographic Imaging (RTI) 2D inverse solver.

    Uses the dual Woodbury identity W^T (W W^T + lambda I)^{-1} y for O(L^3) speed
    where L = number of active RF links << N_pixels = 1024.
    """
    y = np.asarray(link_attenuations, dtype=np.float64)
    tx = np.asarray(tx_coords, dtype=np.float64)
    rx = np.asarray(rx_coord, dtype=np.float64)
    n_links = y.shape[0]
    if n_links == 0:
        return np.zeros((grid, grid), dtype=np.float32)

    xs = np.linspace(0.0, room_size[0], grid)
    ys = np.linspace(0.0, room_size[1], grid)
    gx, gy = np.meshgrid(xs, ys)
    pixels = np.stack([gx.ravel(), gy.ravel()], axis=1)
    n_pix = pixels.shape[0]

    d_rx = np.linalg.norm(pixels - rx[None, :], axis=1)
    W = np.zeros((n_links, n_pix), dtype=np.float64)
    for i in range(n_links):
        d_link = float(np.linalg.norm(tx[i] - rx)) + 1e-6
        d_tx = np.linalg.norm(pixels - tx[i][None, :], axis=1)
        excess = np.maximum(0.0, d_tx + d_rx - d_link)
        W[i] = np.exp(-excess / max(excess_path_m, 1e-3)) / np.sqrt(d_link)

    gram = W @ W.T + reg_lambda * np.eye(n_links, dtype=np.float64)
    alpha = np.linalg.solve(gram, y)
    x_hat = np.maximum(0.0, W.T @ alpha).reshape(grid, grid)
    return normalize_map(x_hat)


def build_modality_tensor(
    modality_maps: dict[str, np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Pack available modalities into a standardized (4, 32, 64) tensor + binary mask (4,)."""
    tensor = np.zeros((len(MODALITIES), TENSOR_H, TENSOR_W), dtype=np.float32)
    mask = np.zeros((len(MODALITIES),), dtype=np.float32)
    for idx, key in enumerate(MODALITIES):
        m = modality_maps.get(key)
        if m is not None:
            tensor[idx] = _resize_to_standard(m)
            mask[idx] = 1.0
    return tensor, mask
