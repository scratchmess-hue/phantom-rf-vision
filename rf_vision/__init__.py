"""PHANTOM // Multi-Modal ISAC RF Vision Engine.

Unified RF signal processing and PyTorch deep-learning package supporting
Wi-Fi CSI (IEEE 802.11bf), 5G mmWave Radar, and LTE/WCDMA Passive Radar
through a standardized (32, 64) modality-masked tensor interface.
"""

from .config import C, COCO17_EDGES, COCO17_NAMES, MODALITIES, RF_SPECS
from .dsp import (
    build_modality_tensor,
    hampel_filter,
    process_5g_mmwave,
    process_cellular_passive_radar,
    process_wifi_csi,
    tikhonov_rti_solve,
)
from .model import RFVisionNet, export_android_weights

__all__ = [
    "C",
    "COCO17_EDGES",
    "COCO17_NAMES",
    "MODALITIES",
    "RF_SPECS",
    "RFVisionNet",
    "build_modality_tensor",
    "export_android_weights",
    "hampel_filter",
    "process_5g_mmwave",
    "process_cellular_passive_radar",
    "process_wifi_csi",
    "tikhonov_rti_solve",
]
