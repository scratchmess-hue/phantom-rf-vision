# PHANTOM // VISIONLESS VISION

> **Camera-Free, 100% Offline Multi-Modal RF & Inaudible Ultrasonic 3D Spatial Sensing Engine + Standalone Android APK**

[![Offline Audited](https://img.shields.io/badge/Permissions-0%20INTERNET%20%7C%200%20CAMERA-00F0FF?style=flat-square)](android-app/app/src/main/AndroidManifest.xml)
[![Platform](https://img.shields.io/badge/Android-API%2026%E2%80%9336%20(Unrooted)-7B2CBF?style=flat-square)](android-app/)
[![Python ISAC](https://img.shields.io/badge/Python-PyTorch%20%2B%20SciPy%20ISAC-FFB020?style=flat-square)](rf_vision/)
[![License: MIT](https://img.shields.io/badge/License-MIT-E8FAFF?style=flat-square)](LICENSE)

**PHANTOM // VISIONLESS VISION** is an open-source, end-to-end **Integrated Sensing and Communication (ISAC)** & **Non-Camera 3D Spatial Mapping** suite uniting two tightly coupled systems:

1. **Multi-Modal Python ISAC & Deep Learning Engine (`rf_vision/`)** — Modular `(32, 64)` modality-masked DSP + PyTorch fusion pipeline supporting **Wi-Fi CSI (IEEE 802.11bf)**, **5G mmWave Radar**, and **LTE/WCDMA Passive Radar** (both physics-consistent simulation and pluggable hardware drivers for **ESP32 `esp-csi`**, **Nexmon**, **SoapySDR / USRP / BladeRF / HackRF**, and **TI IWR6843/AWR1843**), exporting BatchNorm-folded neural weights directly to Android.
2. **Standalone 100% Offline Unrooted Android APK (`android-app/`)** — Turns an **unrooted** smartphone into a real-time, camera-free, hallucination-free **3D Progressive House & Motion Mapper** fusing **every non-camera hardware sensor available on the device**:
   - **Human-Inaudible High-Power Ultrasonic FMCW Sonar (`18.4–22.8 kHz`, `-92 dB` Blackman-Harris window, 48 kHz Stereo/Mono)**
   - **Simultaneous Passive Room Acoustics & Dual-Mic GCC-PHAT Direction-of-Arrival (`80 Hz – 6 kHz`)**
   - **Vibro-Seismic 4-Second Surface Resonance & Floor Footstep Detector (`VibrationEffect` + 200 Hz Accelerometer)**
   - **Multi-Band RF Tomography (`Wi-Fi RTT 802.11mc/az`, Multi-AP `Wi-Fi RSSI`, `5G NR / LTE / WCDMA` Telephony, `BLE Low-Latency`, `UWB` probe, and rootless `USB-OTG` ESP32-CSI / RTL-SDR boost)**
   - **Environmental & 6-DOF Navigation (`Rotation Vector`, `Gyroscope`, `Linear Acceleration`, `Gravity`, `Step Detector`, World-Frame Rotation-Compensated `Magnetometer`, `Barometer`, `Ambient Light Shadow`, `Proximity`, and dynamic OEM `CapSense / SAR` body sensors)**

---

## Live On-Device Screenshots & Multi-Modal Diagnostics

*Captured directly on an unrooted Motorola Edge 50 Fusion (Android 16 / SDK 36) running at 112–138 FPS with 17 active non-camera hardware sensors, 0 `INTERNET` permissions, and 0 `CAMERA` permissions.*

| Launch Invitation | 3D House Map + Lossless PNG | Live Ultrasonic Echo Scope (`+54 dB` @ `7.81m`) |
| :---: | :---: | :---: |
| ![Invitation](docs/screenshots/01_invitation.png) | ![3D Map & Lossless PNG](docs/screenshots/02_3d_map_live.png) | ![Telemetry & Echo Scope](docs/screenshots/03_telemetry_oscilloscope.png) |

| Pure 3D Architectural Mesh (`0` Hallucinated Movers) | Hardware H.264 `.MP4` Video Recording |
| :---: | :---: |
| ![Pure 3D Mesh](docs/screenshots/05_mode_mesh.png) | ![Live MP4 Recording](docs/screenshots/07_mp4_saved.png) |

### Multi-Modal Python ISAC Fusion Output (`rf_vision.py`)
![RF Vision 5-Panel Output](docs/screenshots/rf_vision_output.png)
*1. Wi-Fi CSI Doppler-Subcarrier → 2. 5G mmWave Range-Doppler CA-CFAR → 3. LTE 20 MHz Passive Radar CAF → 4. WCDMA 5 MHz CAF → 5. Fused PyTorch Occupancy Heatmap & COCO-17 Skeleton.*

---

## Pre-Built Standalone APK Download

Download the verified, Scheme v2+v3 signed, 100% offline, camera-free release APK from the **[GitHub Releases](../../releases)** page:

- **`Phantom-Visionless-Vision-v4.0.0.apk`** (`~6.3 MB`, Android 8.0+ / API 26–36, **0 `INTERNET` permissions**, **0 `CAMERA` permissions**)

---

## System Architecture & Workflow

```mermaid
flowchart TD
    subgraph PHY["1. Non-Camera Hardware Sensor Layer (Unrooted Android / External Hardware)"]
        U["Inaudible Ultrasonic Sonar<br/>18.4–22.8 kHz · 48 kHz AudioTrack/Record"]
        V["Vibro-Seismic & 6-DOF IMU<br/>200 Hz Accel · Gyro · RotVec · Steps · Haptics"]
        E["Environmental & Body Sensors<br/>World Mag · Baro · Light Lux · Prox · CapSense"]
        R["Multi-Band RF & USB-OTG<br/>Wi-Fi RTT/RSSI · 5G/LTE/WCDMA · BLE · ESP32/RTL-SDR"]
    end

    subgraph DSP["2. Real-Time DSP & Signal Decoding (20 Hz Loop)"]
        MF["4096-pt Bandpass Hilbert Matched Filter<br/>18.0–23.2 kHz Gate + OS-CFAR + Complex MTI"]
        TDOA["Stereo Dual-Mic GCC-PHAT<br/>Ultrasonic & Audible Azimuth AoA"]
        RTI["Hampel + Butterworth 0.15–3.5 Hz<br/>Dual Woodbury Tikhonov RTI + Standardized (4,32,64) Tensor"]
        NN["Offline RfNeuralPrior<br/>BatchNorm-Folded PyTorch Weights (117.7 KB)"]
    end

    subgraph SLAM["3. Progressive 3D House SLAM (30m × 30m × 6m · 4.0s Epochs)"]
        VOX["Bayesian Log-Odds 3D Voxel Grid<br/>Ray-Carving Free Air + Occupied Surfaces"]
        WALL["4.0s Synthesis Commit<br/>WallQuad3D Extrusion + Breadcrumb Path + Disk Persistence"]
        CLUST["Corroborated MTI Moving Clusters<br/>Height Classification: PET/LOW (<0.85m) vs HUMAN (>=0.85m)"]
    end

    subgraph RENDER["4. 120 FPS Spectral Viewport & Offline Media Export"]
        CAM["3D Perspective Visor + AGSL RuntimeShader<br/>3D MAP · HEAT · MESH · LIVE + 2D Mini-Map"]
        EXP["MediaExportManager<br/>Lossless PNG (MediaStore) · Hardware H.264 MP4 Surface Recorder"]
    end

    U --> MF & TDOA
    V --> VOX & CLUST
    E --> VOX & CLUST
    R --> RTI --> NN
    MF --> VOX & CLUST
    TDOA --> VOX
    NN --> CLUST
    VOX --> WALL --> CAM
    CLUST --> CAM
    CAM --> EXP
```

### End-to-End 4-Second Progressive Mapping Workflow

1. **Launch (`The Invitation`):** Pitch-black obsidian screen (`#040507`) with slow breathing sonar reticle asking *"Would you like to see a Ghost?"* and one glowing `[ YES ]` trigger that requests runtime permissions in a single flow (silently degrading to available sensors if any permission is declined).
2. **Real-Time Ingestion (0.0 s → 4.0 s):**
   - Emits ~8 human-inaudible `18.4–22.8 kHz` Blackman-Harris chirps/sec while capturing 48 kHz Stereo `UNPROCESSED` audio.
   - Automatically locks onto the direct speaker-to-mic peak (`k_direct`) on every frame to eliminate Android audio pipeline latency jitter.
   - Projects every verified ultrasonic bounce along the phone's live 3D IMU pointing ray from its step-odometry world pose `(x, y, z)`, carving free air along the ray and accumulating wall/furniture/ceiling occupancy.
3. **4.0-Second Synthesis Commit (`Epoch #N`):**
   - Fires a calibrated 35 ms vibro-seismic mechanical chirp (`HapticEngine`) to probe surface coupling (`SURFACE COUPLED` vs `HANDHELD`).
   - Extracts verified 3D voxels, stitches adjacent wall columns into translucent extruded 3D architectural wall panels (`WallQuad3D`), expands the 2D top-left mini-floorplan radar, and saves the sparse house map offline (`phantom_house_map_v4.bin`).
   - Continuous scanning as you pan 360° and walk room-to-room **progressively builds and expands the entire 30 m × 30 m × 6 m house layout** without resetting prior geometry (tap **Room Sweep** on the bottom right anytime to clear and re-zero).
4. **Controls ("Toddler-Easy Surface, Mind-Boggling Depth"):**
   - **Left — Mode Orb:** Tap to cycle `3D MAP` → `HEAT` → `MESH` → `LIVE`.
   - **Center — Shutter Ring:** Single tap = **100% lossless `.PNG`** to `Pictures/PhantomRF/` with preview + Share pill. Press & hold = **Hardware H.264 `.MP4` video** (`720×1280 @ 30 FPS, 6 Mbps`) to `Movies/PhantomRF/` with live `REC MM:SS` badge.
   - **Right — Room Sweep:** 1.5-second 3D sonar sweep that re-zeros baselines and clears the voxel map for a fresh room scan.
   - **Secret Pro Telemetry Drawer:** Swipe down from the **top-right corner** to inspect the live `0.35m – 10.0m` **Ultrasonic Echo Oscilloscope**, active sensor count, voxel/wall area counters, `[ ULTRA:MAX / ULTRA:LOW / MUTE ]` power selector, and `[ HUD:ON / OFF ]`. Swipe up to hide.

---

## Complete Mathematical Foundations

### 1. Human-Inaudible Ultrasonic FMCW Chirp & Bandpass Analytic Matched Filter

To avoid irritating audible noise while achieving centimeter-scale physical ranging up to 10 m on standard `fs = 48,000 Hz` smartphone audio hardware, PHANTOM synthesizes a linear frequency-modulated chirp strictly above the adult human hearing ceiling ($f_0 = 18.4\text{ kHz}$, $f_1 = 22.8\text{ kHz}$, $B = 4.4\text{ kHz}$, duration $T = 20\text{ ms}$, $N_c = 960$ samples) tapered by an exact **4-term Blackman-Harris window** ($-92\text{ dB}$ sidelobes, eliminating audible onset/offset clicks):

$$w_{\text{BH}}[n] = a_0 - a_1 \cos\!\left(\frac{2\pi n}{N_c - 1}\right) + a_2 \cos\!\left(\frac{4\pi n}{N_c - 1}\right) - a_3 \cos\!\left(\frac{6\pi n}{N_c - 1}\right)$$

$$x_{\text{tx}}[n] = w_{\text{BH}}[n] \cdot \sin\!\left(2\pi \left(f_0 t_n + \frac{f_1 - f_0}{2T} t_n^2\right)\right), \qquad t_n = \frac{n}{f_s}$$

With speed of sound $c = 343.0\text{ m/s}$, the physical range resolution and pulse-compression processing gain are:

$$\Delta R = \frac{c}{2 B} = \frac{343}{2 \times 4400} \approx 3.90\text{ cm}, \qquad G_{\text{pc}} = 10\log_{10}(B \cdot T) = 10\log_{10}(88) \approx +19.4\text{ dB}$$

On each 4096-sample (`85.33 ms`, $\sim 14.6\text{ m}$ round-trip) capture $y_{\text{rx}}[n]$, PHANTOM computes a **frequency-domain bandpass-gated analytic Hilbert matched filter** (retaining only positive frequency bins $k \in [k_{18.0\text{ kHz}}, k_{23.2\text{ kHz}}]$, rejecting $>70\text{ dB}$ of speech, TV, and ambient room noise):

$$Z[k] = \begin{cases} \dfrac{2}{\|X_{\text{tx}}\|_2^2}\, Y_{\text{rx}}[k]\, X_{\text{tx}}^*[k], & k \in [1536, 1979] \\[6pt] 0, & \text{otherwise} \end{cases}, \qquad z[n] = \mathcal{F}^{-1}\{Z\}[n]$$

Locking automatically onto the direct speaker-to-mic peak $n_0 = \arg\max_{n < 1800} |z[n]|$ cancels Android audio pipeline latency jitter, converting sample lag $\Delta n = n - n_0$ into exact physical range:

$$r(\Delta n) = \frac{c \cdot \Delta n}{2 f_s}, \qquad \text{SNR}_{\text{dB}}(r) = 20 \log_{10}\!\left(\frac{|z[n_0 + \Delta n]|}{\sigma_{\text{med}}}\right) + 3.5 \log_{10}(\max(r, 1))$$

where $\sigma_{\text{med}}$ is the robust 35th-percentile ultrasonic noise floor. Physical bounce peaks are isolated via **1D Ordered-Statistic CFAR (OS-CFAR)** requiring $\text{SNR}_{\text{dB}}(r) > \text{median}_{\text{train}}(r) + 4.5\text{ dB}$.

### 2. Complex Phase-Aware Coherent MTI & Stereo Dual-Mic GCC-PHAT AoA

Static room walls maintain constant complex phase and amplitude relative to the direct path $e^{j\phi_0} = z[n_0]/|z[n_0]|$. De-rotating each echo bin $\tilde{z}_t(r) = z_t(r) e^{-j\phi_0} / \sigma_{\text{med}}$ and subtracting a slow exponential moving average isolates sub-millimeter living motion & breathing (a $1\text{ mm}$ chest displacement shifts a $20\text{ kHz}$ wave by $\Delta\phi = \frac{4\pi \cdot 0.001}{0.01715} \approx 42^\circ$):

$$\Delta z_t(r) = \left|\tilde{z}_t(r) - \bar{z}_{\text{static},t}(r)\right|, \qquad \bar{z}_{\text{static},t} = 0.88\,\bar{z}_{\text{static},t-1} + 0.12\,\tilde{z}_t$$

On stereo dual-microphone devices (baseline $d \approx 0.155\text{ m}$), lateral echo angle-of-arrival is decoded via band-limited **GCC-PHAT**:

$$R_{\text{PHAT}}[\tau] = \mathcal{F}^{-1}\!\left\{\frac{L[k] R^*[k]}{|L[k] R^*[k]| + \epsilon}\right\}[\tau], \qquad \theta_{\text{AoA}} = \arcsin\!\left(\operatorname{clip}\!\left(\frac{c \cdot \tau^*}{f_s \cdot d}, -0.9, 0.9\right)\right)$$

### 3. Progressive 3D Bayesian Log-Odds Occupancy Voxel SLAM

Let $\mathbf{p}_{\text{phone}}(t) = (x_t, y_t, z_t)$ denote the phone's 6-DOF indoor trajectory integrated from IMU step detection ($0.68\text{ m/step}$ along compass heading $\psi_t$) and barometric relative altitude $\Delta z_{\text{baro}} = 44330\left(1 - (P/P_0)^{1/5.255}\right)$. Every physical bounce $(r, \theta_{\text{AoA}})$ maps into a persistent `120 × 120 × 24` (`30m × 30m × 6m`, $0.25\text{ m}$ voxel) log-odds grid $L(\mathbf{v}) = \ln \frac{p(\mathbf{v})}{1 - p(\mathbf{v})}$:

- **Free-space ray carving** ($0.40\text{ m} \le s < r_{\text{hit}} - 0.22\text{ m}$): $L(\mathbf{v}(s)) \leftarrow \operatorname{clip}(L - 0.14,\; -4.0,\; 6.0)$
- **Occupied surface update** ($s = r_{\text{hit}}$): $L(\mathbf{v}_{\text{hit}}) \leftarrow \operatorname{clip}(L + 0.78 \cdot w_{\text{SNR}},\; -4.0,\; 6.0)$

World-frame rotation-compensated magnetic anomalies $\Delta\mathbf{B}_w = \mathbf{R}_{\text{IMU}}\mathbf{B}_{\text{dev}} - \text{EMA}(\mathbf{R}_{\text{IMU}}\mathbf{B}_{\text{dev}})$ stamp ferromagnetic structures (`VoxelKind.MAGNETIC_METAL`) without false triggers when rotating the handset. Every **4.0 seconds**, occupied columns ($L \ge 0.45$) are stitched into extruded architectural wall panels (`WallQuad3D`).

### 4. Multi-Modal RF DSP & Radio Tomographic Imaging (Python ISAC + Android)

All four RF modalities conform to a standardized `(32, 64)` tensor interface so any subset of sensors runs via **energy-preserving modality masking**:

$$\tilde{\mathbf{X}} = \frac{\mathbf{X} \odot \mathbf{M}}{\max\!\left(\frac{1}{M}\sum_{m=1}^{M} M_m,\; \frac{1}{M}\right)}$$

1. **Wi-Fi CSI (IEEE 802.11bf):** Static clutter removal + Hanning Doppler FFT across $P = 32$ packets and $K = 64$ subcarriers:
   $$S_{\text{CSI}}[d, k] = \log\!\left(1 + \frac{1}{N_a} \sum_{a=1}^{N_a} \left|\mathcal{F}_{p \to d}\!\left\{\left(H[p,k,a] - \bar{H}[k,a]\right) w[p]\right\}\right|\right)$$
2. **Cellular Passive Radar (5G Sub-6 / LTE / WCDMA):** Multi-tap **Extensive Cancellation Algorithm (ECA)** least-squares Direct-Signal Interference (DSI) projection $\mathbf{s}_{\text{clean}} = \mathbf{s}_{\text{surv}} - \mathbf{X}(\mathbf{X}^H\mathbf{X} + \epsilon\mathbf{I})^{-1}\mathbf{X}^H\mathbf{s}_{\text{surv}}$, followed by vectorized FFT **Cross-Ambiguity Function (CAF)**:
   $$\chi(\tau, f_d) = \left|\mathcal{F}^{-1}\!\left\{\mathcal{F}\{s_{\text{clean}} \cdot w\} \cdot \mathcal{F}\!\left\{s_{\text{ref}} \cdot w \cdot e^{j2\pi f_d t}\right\}^*\right\}[\tau]\right|$$
3. **5G mmWave Radar (28 / 60 GHz):** 2D Range-Doppler FFT + **Guard-Excluded 2D CA-CFAR** + 64-point Azimuth Angle FFT $\theta = \arcsin\big((b_{\max} - 32)/32\big)$.
4. **Unrooted Android RF Signal Conditioning & Dual Woodbury Tikhonov RTI:**
   - **Hampel Outlier Filter** with quantized-dBm MAD floor $\tau = \max(3\cdot 1.4826\cdot \text{MAD},\; 0.35\text{ dB})$
   - **2nd-Order Butterworth Bandpass (`0.15–3.5 Hz`)** via cascaded Direct-Form II Transposed biquads + IMU self-motion rejection $g_{\text{IMU}} = \exp\big(-0.72 \max(0, \|\mathbf{a}\| + 1.85\|\boldsymbol{\omega}\| - 0.35)\big)$
   - **Dual Woodbury Tikhonov RTI ($L \ll N = 1024$ pixels):**
     $$\hat{\mathbf{x}} = \mathbf{W}^\top \left(\mathbf{W}\mathbf{W}^\top + \lambda \mathbf{I}_L\right)^{-1} \Delta\mathbf{y}, \qquad W_{l,j} = \frac{1}{\sqrt{d_l}}\exp\!\left(-\frac{d_{\text{tx},j} + d_{\text{rx},j} - d_l}{\sigma_e}\right)$$

---

## Honest Physics & Sensor Capability Matrix

PHANTOM strictly separates real physical measurements from hallucinations:

| Modality / Sensor | Unrooted Stock Android | With Optional External Hardware | Physical Spatial Resolution |
| :--- | :--- | :--- | :--- |
| **Inaudible Ultrasonic Sonar (18.4–22.8 kHz)** | Native (`AudioTrack` + Stereo `AudioRecord`) | Built-in | **~3.9 cm range**, up to **10 m** walls, doors, ceiling, moving humans & low-height pets |
| **Passive Room Acoustics + Vibro-Seismic** | Native (Mic + `VibrationEffect` + 200 Hz Accel) | Built-in | Surface coupling, floor footsteps/paw vibrations, stereo audio AoA |
| **3D World-Frame Magnetometer + Barometer + Light + CapSense** | Native (auto-discovered dynamically) | Built-in | Ferromagnetic wall/appliance markers, multi-floor height, body shadows |
| **Wi-Fi Sensing** | `WifiRttManager` (802.11mc) + multi-BSSID RSSI | **ESP32 (`esp-csi`)** via USB-OTG / **Nexmon** | Coarse room RF shadows (unrooted) → sub-meter Doppler CSI (USB-OTG) |
| **Cellular (5G NR / LTE / WCDMA) & BLE** | `TelephonyManager` RSRP/RSRQ/SINR/TA + BLE | **RTL-SDR** (USB-OTG) / **USRP + SoapySDR** | Through-wall RF disturbance (unrooted) → Passive Radar CAF (SDR) |
| **5G mmWave Radar** | — | **TI IWR6843 / AWR1843** (Python `rf_vision/`) | Centimeter 3D point-cloud + velocity + azimuth |

---

## Project Directory Structure

```text
phantom-rf-vision/
├── README.md                                  # Complete tutorial, math, workflow & screenshots
├── LICENSE                                    # MIT License
├── docs/screenshots/                          # Real on-device Android 16 & Python ISAC screenshots
├── rf_vision/                                 # Part 1: Modular Multi-Modal Python ISAC & PyTorch Suite
│   ├── config.py                              # Physics constants, RF_SPECS, COCO-17 topology
│   ├── drivers.py                             # Simulator + ESP32-CSI, Nexmon, SoapySDR, TI mmWave drivers
│   ├── dsp.py                                 # Vectorized CSI FFT, ECA+CAF, 2D CA-CFAR, Hampel, Tikhonov RTI
│   ├── model.py                               # Modality-masked RFVisionNet + BatchNorm-folded Android exporter
│   ├── rf_vision.py                           # CLI: train, evaluate, visualize & export weights
│   └── tests/test_rf_vision.py                # Pytest verification suite
├── android-app/                               # Part 2: Standalone 100% Offline Android Studio Project
│   ├── settings.gradle.kts & build.gradle.kts # Standard Gradle Kotlin DSL
│   └── app/src/main/
│       ├── AndroidManifest.xml                # Zero INTERNET, Zero CAMERA permissions
│       ├── assets/rf_vision_weights.bin       # Trained BatchNorm-folded PyTorch weights (117.7 KB)
│       ├── res/xml/usb_device_filter.xml      # ESP32 & RTL-SDR USB-OTG host filter
│       └── kotlin/com/phantom/rfvision/
│           ├── MainActivity.kt                # Lifecycle, single-flow permissions, 4s epoch loop
│           ├── sensor/
│           │   ├── AcousticSonarEngine.kt     # 18.4–22.8 kHz Blackman-Harris Hilbert sonar + Complex MTI
│           │   ├── RfSensorEngine.kt          # All non-camera sensors (Wi-Fi/5G/LTE/BLE/Mag/Baro/Light/CapSense/IMU)
│           │   └── UsbOtgRfDriver.kt          # Rootless Android UsbManager ESP32-CSI & RTL-SDR host driver
│           ├── dsp/
│           │   ├── Progressive3DSlamEngine.kt # 30m×30m×6m Bayesian log-odds voxel SLAM + WallQuad3D + MTI clusters
│           │   ├── TomographyMathEngine.kt    # Hampel, Butterworth, Dual Woodbury Tikhonov RTI, Kalman
│           │   └── RfNeuralPrior.kt           # Pure-Kotlin offline neural forward pass
│           ├── render/
│           │   ├── GhostRenderer.kt           # 120 FPS 3D perspective visor, walls, heatmaps, mini-map, skeletons
│           │   └── GhostShaderCanvas.kt       # Compose Canvas + Android 13+ AGSL RuntimeShader + 3D orbit
│           ├── export/MediaExportManager.kt   # 100% lossless PNG + Hardware MediaCodec Surface H.264 MP4
│           ├── haptic/HapticEngine.kt         # Presence heartbeat, shutter click & 4s vibro-seismic chirp
│           └── ui/                            # PhantomTheme, InvitationOverlay, ToddlerSimpleDock, PhantomScreen
└── tools/build_phantom_apk.py                 # Standalone CLI APK compiler, JUnit 5 runner & offline auditor
```

---

## Step-by-Step Build & Quick-Start Tutorial

### 1. Run & Test the Multi-Modal Python ISAC Engine (Out-of-the-Box Simulation)

```bash
cd rf_vision
pip install -r requirements.txt
pytest -v tests/test_rf_vision.py

# Train modality-masked RFVisionNet, generate 5-panel visualization & export Android weights
cd ..
python -m rf_vision.rf_vision \
  --samples 220 \
  --epochs 90 \
  --output-png docs/screenshots/rf_vision_output.png \
  --export-android android-app/app/src/main/assets/rf_vision_weights.bin
```

### 2. Plug In Real RF Hardware (Python Backend)

```python
from rf_vision.drivers import ESP32CSIDriver, SoapySDRPassiveRadarDriver, TIMmWaveRadarDriver
from rf_vision.dsp import build_modality_tensor, process_wifi_csi, process_cellular_passive_radar, process_5g_mmwave

# Example: ESP32 esp-csi over USB serial (921600 bps)
wifi_drv = ESP32CSIDriver(port="/dev/ttyUSB0", baudrate=921600)
wifi_drv.open()
wifi_map = process_wifi_csi(wifi_drv.read_frame())         # -> (32, 64) float32
tensor, mask = build_modality_tensor({"wifi": wifi_map})   # -> (4, 32, 64), mask=[1, 0, 0, 0]
```

### 3. Compile the Standalone Offline Android APK (`./gradlew assembleRelease`)

#### Option A — Android Studio / Standard Gradle (Linux, macOS, Windows)
```bash
cd android-app
./gradlew test assembleRelease
# Signed/unsigned APK output:
# android-app/app/build/outputs/apk/release/
```

#### Option B — Direct On-Device ARM64 Build + Security Audit
```bash
# Optional: supply your own release signing keystore via environment variables
export PHANTOM_KEYSTORE_PATH=/path/to/your-release.keystore
export PHANTOM_KEYSTORE_PASS=<your-passphrase>
export PHANTOM_KEY_ALIAS=<your-alias>

python3 tools/build_phantom_apk.py assembleRelease
```
The build script automatically runs:
1. All **5 Kotlin JUnit 5 tests** (including exact `18.4–22.8 kHz` ultrasonic matched-filter `< 5 cm` ranging under loud 1 kHz room speech interference + 4-second progressive 3D SLAM + `PET / LOW` classification).
2. Strict **Zero-`INTERNET` & Zero-`CAMERA` Manifest + Post-Build `aapt2` Binary Audit**.
3. APK Signature Scheme v2 + v3 verification.

### 4. Field Scanning Guide (Mapping Your Room & House)

1. Open **PHANTOM**, tap **`[ YES ]`**, and grant Microphone + Location/Nearby permissions (for ultrasonic echoes and Wi-Fi/Cellular radios).
2. Hold your phone upright at chest height and **slowly pan 360°** across walls, doorways, and furniture. Watch the thin **4-second progress ring** around the top center Aura Dot — every 4 seconds, new denoised 3D architectural walls commit and expand both the 3D scene and the top-left 2D mini-floorplan.
3. **Walk room-to-room** to progressively expand the `30m × 30m × 6m` house map along your cyan breadcrumb trail (your map persists locally offline until you tap **Room Sweep**).
4. **Swipe down from the top-right corner** anytime to open the **Pro Telemetry Drawer** and inspect the live `0.35m – 10.0m` ultrasonic echo oscilloscope, sensor count, and ultrasonic power toggle (`[ ULTRA:MAX ]` / `[ ULTRA:LOW ]` / `[ SONAR:MUTE ]`).
5. **Drag** anywhere on the viewport to orbit the 3D house model; **double-tap** to re-center.

---

## Privacy & Security Architecture

- **Zero `INTERNET` Permission:** Verified at both source and compiled binary APK stages; zero telemetry, zero analytics, zero cloud APIs.
- **Zero `CAMERA` Permission:** True visionless sensing — no optical camera frames are ever accessed.
- **Zero Persistent Audio Recording:** 48 kHz ultrasonic PCM buffers live exclusively in fixed 4096-sample RAM arrays and are overwritten every ~125 ms.
- **Anonymized Radio IDs:** Wi-Fi BSSIDs, BLE MACs, and Cell IDs are one-way hashed in memory and never logged, displayed, or exported.

---

## License

Released under the [MIT License](LICENSE).
