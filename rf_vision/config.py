"""Physics constants, RF modality specifications, and COCO-17 skeleton topology."""

from __future__ import annotations

C: float = 299_792_458.0  # Speed of light in vacuum (m/s)

# Standardized per-modality feature tensor dimensions: (Doppler/Time=32, Range/Subcarrier=64)
TENSOR_H: int = 32
TENSOR_W: int = 64
HEATMAP_GRID: int = 32
NUM_KEYPOINTS: int = 17

MODALITIES: tuple[str, ...] = ("wifi", "5g_mm", "lte", "wcdma")

RF_SPECS: dict[str, dict[str, float | int]] = {
    "wifi": {
        "fc": 5.2e9,
        "bw": 160e6,
        "subcarriers": 64,
        "packets": 32,
        "antennas": 3,
        "frame_duration_s": 0.32,
    },
    "5g_mm": {
        "fc": 28.0e9,
        "bw": 400e6,
        "samples": 64,
        "chirps": 32,
        "rx": 4,
        "max_range_m": 15.0,
        "max_vel_mps": 6.0,
    },
    "lte": {
        "fc": 2.6e9,
        "bw": 20e6,
        "fs": 30.72e6,
        "n_iq": 2048,
        "eca_taps": 3,
    },
    "wcdma": {
        "fc": 2.1e9,
        "bw": 5e6,
        "fs": 7.68e6,
        "n_iq": 2048,
        "eca_taps": 3,
    },
}

COCO17_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# Anatomical limb connections for 17-point COCO skeleton rendering
COCO17_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),        # Head
    (0, 5), (0, 6), (5, 6),                # Neck / Shoulders
    (5, 7), (7, 9),                        # Left Arm
    (6, 8), (8, 10),                       # Right Arm
    (5, 11), (6, 12), (11, 12),            # Torso
    (11, 13), (13, 15),                    # Left Leg
    (12, 14), (14, 16),                    # Right Leg
)
