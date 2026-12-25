"""Physics-consistent RF simulator & pluggable real hardware drivers.

Supports:
- Simulation mode (runs out-of-the-box with zero hardware)
- Wi-Fi CSI: ESP32 (`esp-csi` over UART/pyserial) & Intel 5300 / Nexmon UDP stream
- Cellular Passive Radar (5G Sub-6 / LTE / WCDMA): Dual-channel SoapySDR (USRP/BladeRF/HackRF)
- 5G mmWave / 60GHz Radar: TI IWR6843 / AWR1843 UART TLV & DCA1000 LVDS stream
"""

from __future__ import annotations

import abc
import math
import socket
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal

from .config import C, RF_SPECS


@dataclass
class TargetState:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    r: float
    v: float
    angle: float
    gait_phase: float = 0.0
    breath_phase: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "vx": self.vx,
            "vy": self.vy,
            "r": self.r,
            "v": self.v,
            "angle": self.angle,
            "gait_phase": self.gait_phase,
            "breath_phase": self.breath_phase,
        }


class RFModalityDriver(abc.ABC):
    """Abstract interface for any pluggable physical or simulated RF sensor backend."""

    modality: str

    @abc.abstractmethod
    def open(self) -> None:
        """Initialize hardware device or transport handle."""

    @abc.abstractmethod
    def read_frame(self, target: TargetState | None = None) -> Any:
        """Capture one raw sensor frame."""

    def close(self) -> None:
        """Release hardware resources cleanly."""


class RFEnvironmentSimulator:
    """Generates physically consistent RF returns for a moving human target
    across Wi-Fi CSI, 5G mmWave, LTE, and WCDMA simultaneously.
    """

    def __init__(self, room_size: tuple[float, float] = (10.0, 10.0), seed: int | None = None):
        self.room_w, self.room_h = room_size
        self.rng = np.random.default_rng(seed)

    def generate_target(self) -> TargetState:
        x = float(self.rng.uniform(1.5, self.room_w - 1.5))
        y = float(self.rng.uniform(1.5, self.room_h - 1.5))
        z = float(self.rng.uniform(0.95, 1.35))
        vx = float(self.rng.uniform(-1.5, 1.5))
        vy = float(self.rng.uniform(-1.5, 1.5))
        r = math.hypot(x, y)
        v_radial = (x * vx + y * vy) / (r + 1e-6)
        angle = math.atan2(y - self.room_h * 0.5, x)
        gait_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        breath_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        return TargetState(
            x=x, y=y, z=z, vx=vx, vy=vy, r=r, v=v_radial, angle=angle,
            gait_phase=gait_phase, breath_phase=breath_phase,
        )

    def capture_wifi_csi(self, target: TargetState) -> np.ndarray:
        """Simulate complex Wi-Fi CSI cube of shape (packets=32, subcarriers=64, antennas=3)."""
        cfg = RF_SPECS["wifi"]
        packets = int(cfg["packets"])
        subcarriers = int(cfg["subcarriers"])
        antennas = int(cfg["antennas"])
        dur = float(cfg["frame_duration_s"])

        t = np.linspace(0.0, dur, packets)[:, None, None]
        k = np.arange(subcarriers)[None, :, None]
        a = np.arange(antennas)[None, None, :]

        lam = C / float(cfg["fc"])
        f_d = 2.0 * target.v / lam
        tau = 2.0 * target.r / C
        df = float(cfg["bw"]) / subcarriers

        breathing = 0.005 * np.sin(2.0 * np.pi * 0.28 * t + target.breath_phase)
        limb = 0.012 * np.sin(2.0 * np.pi * 1.4 * t + target.gait_phase)
        phase = 2.0 * np.pi * (
            f_d * t
            - k * df * tau
            + 0.5 * a * np.sin(target.angle)
            + 2.0 * (breathing + limb) / lam
        )
        static_clutter = np.exp(1j * self.rng.uniform(0.0, 2.0 * np.pi, (1, subcarriers, antennas)))
        dynamic_path = 0.35 * np.exp(1j * phase)
        noise = 0.05 * (self.rng.standard_normal(phase.shape) + 1j * self.rng.standard_normal(phase.shape))
        return (static_clutter + dynamic_path + noise).astype(np.complex64)

    def capture_cellular_iq(
        self, target: TargetState, mode: str = "lte"
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Simulate dual-channel passive radar I/Q (Reference + Surveillance)."""
        cfg = RF_SPECS[mode]
        n = int(cfg["n_iq"])
        fs = float(cfg["fs"])
        t = np.arange(n, dtype=np.float64) / fs

        s_ref = (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)) / np.sqrt(2.0)
        b, a_filt = signal.butter(4, min(0.95, (float(cfg["bw"]) / 2.0) / (fs / 2.0)))
        s_ref = signal.lfilter(b, a_filt, s_ref)

        delay_samples = int(np.clip((2.0 * target.r / C) * fs, 1, 60))
        lam = C / float(cfg["fc"])
        f_d = 2.0 * target.v / lam
        # Effective slow-time CPI scaling (100 ms coherent integration mapped across burst)
        t_cpi = np.linspace(0.0, 0.10, n, dtype=np.float64)

        s_target = np.roll(s_ref, delay_samples) * np.exp(1j * 2.0 * np.pi * f_d * t_cpi)
        s_multipath = 0.18 * np.roll(s_ref, 1)
        s_surv = (
            0.80 * s_ref
            + s_multipath
            + 0.30 * s_target
            + 0.08 * (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n))
        )
        return s_ref.astype(np.complex64), s_surv.astype(np.complex64), fs

    def capture_5g_mmwave(self, target: TargetState) -> np.ndarray:
        """Simulate 28 GHz / 60 GHz FMCW mmWave raw ADC cube (chirps=32, samples=64, rx=4)."""
        cfg = RF_SPECS["5g_mm"]
        chirps = int(cfg["chirps"])
        samples = int(cfg["samples"])
        rx = int(cfg["rx"])

        c_idx = np.arange(chirps)[:, None, None]
        s_idx = np.arange(samples)[None, :, None]
        r_idx = np.arange(rx)[None, None, :]

        r_norm = float(np.clip(target.r / float(cfg["max_range_m"]), 0.05, 0.90))
        v_norm = float(np.clip(target.v / float(cfg["max_vel_mps"]), -0.45, 0.45))

        phase_torso = 2.0 * np.pi * (r_norm * s_idx + v_norm * c_idx + 0.5 * np.sin(target.angle) * r_idx)
        phase_limb = 2.0 * np.pi * (
            np.clip(r_norm + 0.02, 0.05, 0.94) * s_idx
            + np.clip(v_norm + 0.06 * math.sin(target.gait_phase), -0.48, 0.48) * c_idx
            + 0.5 * np.sin(target.angle + 0.05) * r_idx
        )
        cube = (
            1.0 * np.exp(1j * phase_torso)
            + 0.30 * np.exp(1j * phase_limb)
            + 0.14 * (self.rng.standard_normal((chirps, samples, rx)) + 1j * self.rng.standard_normal((chirps, samples, rx)))
        )
        return cube.astype(np.complex64)


class ESP32CSIDriver(RFModalityDriver):
    """Real Wi-Fi CSI backend reading ESP-CSI (`CSI_DATA,...`) frames via pyserial."""

    modality = "wifi"

    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 921600, packets: int = 32, subcarriers: int = 64):
        self.port = port
        self.baudrate = baudrate
        self.packets = packets
        self.subcarriers = subcarriers
        self._ser: Any = None

    def open(self) -> None:
        import serial  # type: ignore[import-untyped]

        self._ser = serial.Serial(self.port, self.baudrate, timeout=1.0)

    @staticmethod
    def parse_csi_line(line: str, subcarriers: int = 64) -> np.ndarray | None:
        """Parse an `ESP-CSI` CSV line containing `[imag0 real0 imag1 real1 ...]`."""
        if "CSI_DATA" not in line or "[" not in line or "]" not in line:
            return None
        bracket = line[line.index("[") + 1 : line.index("]")]
        nums = [int(tok) for tok in bracket.replace(",", " ").split() if tok.lstrip("-").isdigit()]
        if len(nums) < 4:
            return None
        pairs = len(nums) // 2
        iq = np.array([complex(nums[2 * i + 1], nums[2 * i]) for i in range(pairs)], dtype=np.complex64)
        out = np.zeros(subcarriers, dtype=np.complex64)
        copy_n = min(subcarriers, pairs)
        out[:copy_n] = iq[:copy_n]
        return out

    def read_frame(self, target: TargetState | None = None) -> np.ndarray:
        if self._ser is None:
            raise RuntimeError("ESP32CSIDriver not opened. Call .open() first.")
        cube = np.zeros((self.packets, self.subcarriers, 1), dtype=np.complex64)
        collected = 0
        while collected < self.packets:
            raw = self._ser.readline().decode("utf-8", errors="ignore")
            vec = self.parse_csi_line(raw, self.subcarriers)
            if vec is not None:
                cube[collected, :, 0] = vec
                collected += 1
        return cube

    def close(self) -> None:
        if self._ser is not None:
            self._ser.close()
            self._ser = None


class NexmonCSIDriver(RFModalityDriver):
    """Real Wi-Fi CSI backend for Nexmon CSI Extractor UDP packets (port 5500)."""

    modality = "wifi"

    def __init__(self, bind_host: str = "0.0.0.0", port: int = 5500, packets: int = 32, subcarriers: int = 64):
        self.bind_host = bind_host
        self.port = port
        self.packets = packets
        self.subcarriers = subcarriers
        self._sock: socket.socket | None = None

    def open(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(2.0)
        self._sock.bind((self.bind_host, self.port))

    @staticmethod
    def parse_nexmon_payload(payload: bytes, subcarriers: int = 64) -> np.ndarray | None:
        """Decode Nexmon CSI UDP header (18 bytes) + int16 I/Q subcarrier payload."""
        if len(payload) < 18 + 4:
            return None
        iq_bytes = payload[18:]
        n_int16 = len(iq_bytes) // 2
        vals = struct.unpack(f"<{n_int16}h", iq_bytes[: n_int16 * 2])
        pairs = n_int16 // 2
        out = np.zeros(subcarriers, dtype=np.complex64)
        copy_n = min(subcarriers, pairs)
        for i in range(copy_n):
            out[i] = complex(vals[2 * i], vals[2 * i + 1])
        return out

    def read_frame(self, target: TargetState | None = None) -> np.ndarray:
        if self._sock is None:
            raise RuntimeError("NexmonCSIDriver not opened. Call .open() first.")
        cube = np.zeros((self.packets, self.subcarriers, 1), dtype=np.complex64)
        for p in range(self.packets):
            pkt, _ = self._sock.recvfrom(4096)
            vec = self.parse_nexmon_payload(pkt, self.subcarriers)
            if vec is not None:
                cube[p, :, 0] = vec
        return cube

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None


class SoapySDRPassiveRadarDriver(RFModalityDriver):
    """Dual-channel coherent SDR driver (USRP / BladeRF / HackRF via SoapySDR).

    ch0 = Reference antenna pointed toward cellular eNodeB/gNodeB tower.
    ch1 = Surveillance antenna pointed toward the sensing region.
    """

    def __init__(self, mode: str = "lte", driver_args: str = "driver=uhd"):
        self.modality = mode
        self.driver_args = driver_args
        self.cfg = RF_SPECS[mode]
        self._sdr: Any = None
        self._stream: Any = None

    def open(self) -> None:
        import SoapySDR  # type: ignore[import-untyped]
        from SoapySDR import SOAPY_SDR_CF32, SOAPY_SDR_RX  # type: ignore[import-untyped]

        self._sdr = SoapySDR.Device(self.driver_args)
        for ch in (0, 1):
            self._sdr.setSampleRate(SOAPY_SDR_RX, ch, float(self.cfg["fs"]))
            self._sdr.setFrequency(SOAPY_SDR_RX, ch, float(self.cfg["fc"]))
            self._sdr.setBandwidth(SOAPY_SDR_RX, ch, float(self.cfg["bw"]))
            self._sdr.setGainMode(SOAPY_SDR_RX, ch, True)
        self._stream = self._sdr.setupStream(SOAPY_SDR_RX, SOAPY_SDR_CF32, [0, 1])
        self._sdr.activateStream(self._stream)

    def read_frame(self, target: TargetState | None = None) -> tuple[np.ndarray, np.ndarray, float]:
        if self._sdr is None or self._stream is None:
            raise RuntimeError("SoapySDRPassiveRadarDriver not opened.")
        n = int(self.cfg["n_iq"])
        buf_ref = np.zeros(n, dtype=np.complex64)
        buf_surv = np.zeros(n, dtype=np.complex64)
        self._sdr.readStream(self._stream, [buf_ref, buf_surv], n)
        return buf_ref, buf_surv, float(self.cfg["fs"])

    def close(self) -> None:
        if self._sdr is not None and self._stream is not None:
            self._sdr.deactivateStream(self._stream)
            self._sdr.closeStream(self._stream)
            self._stream = None
            self._sdr = None


class TIMmWaveRadarDriver(RFModalityDriver):
    """TI IWR6843 / AWR1843 mmWave radar driver supporting DCA1000 UDP raw ADC cubes."""

    modality = "5g_mm"

    def __init__(self, udp_port: int = 4098, chirps: int = 32, samples: int = 64, rx: int = 4):
        self.udp_port = udp_port
        self.chirps = chirps
        self.samples = samples
        self.rx = rx
        self._sock: socket.socket | None = None

    def open(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(2.0)
        self._sock.bind(("0.0.0.0", self.udp_port))

    @staticmethod
    def parse_lvds_adc_bytes(raw: bytes, chirps: int = 32, samples: int = 64, rx: int = 4) -> np.ndarray:
        """Unpack interleaved int16 I/Q LVDS buffer into (chirps, samples, rx) complex64 cube."""
        expected_vals = chirps * samples * rx * 2
        arr = np.frombuffer(raw[: expected_vals * 2], dtype=np.int16).astype(np.float32)
        if arr.size < expected_vals:
            arr = np.pad(arr, (0, expected_vals - arr.size))
        iq = arr[0::2] + 1j * arr[1::2]
        return iq.reshape((chirps, samples, rx)).astype(np.complex64)

    def read_frame(self, target: TargetState | None = None) -> np.ndarray:
        if self._sock is None:
            raise RuntimeError("TIMmWaveRadarDriver not opened.")
        needed = self.chirps * self.samples * self.rx * 4
        buf = bytearray()
        while len(buf) < needed:
            pkt, _ = self._sock.recvfrom(4096)
            buf.extend(pkt[10:] if len(pkt) > 10 else pkt)
        return self.parse_lvds_adc_bytes(bytes(buf), self.chirps, self.samples, self.rx)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None
