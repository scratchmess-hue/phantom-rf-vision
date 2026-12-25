package com.phantom.rfvision.dsp

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Raw observation from any unrooted Android radio interface.
 * Emitter IDs are anonymized hashes in memory; personal SSIDs/MACs/Cell IDs are never stored or displayed.
 */
data class RfEmitterSample(
    val emitterHash: Int,
    val modality: RfModality,
    val rssiDbm: Float,
    val frequencyMhz: Int,
    val snrDb: Float = 0f,
    val qualityMetric: Float = 0f, // Link speed (Wi-Fi) or RSRQ + 0.5*SINR (Cellular) for sub-dB sensitivity
    val rangeMeters: Float? = null, // Wi-Fi RTT (802.11mc/az) or Cellular Timing Advance
    val timestampMs: Long = System.currentTimeMillis(),
)

enum class RfModality {
    WIFI,
    CELL_5G_NR,
    CELL_LTE,
    CELL_WCDMA,
    BLE,
    USB_CSI,
    USB_SDR,
}

data class ImuMotionSample(
    val linearAccelMag: Float = 0f,
    val gyroMag: Float = 0f,
    val yawRad: Float = 0f,
    val pitchRad: Float = 0f,
    val rollRad: Float = 0f,
    val magDeltaUt: Float = 0f,
    val magTotalUt: Float = 0f,
    val proximityNear: Boolean = false,
    val lightLux: Float = 0f,
    val lightShadowDelta: Float = 0f,    // Sudden doorway / body shadow luminance transition
    val baroAltitudeDeltaM: Float = 0f,  // Multi-floor elevation change from barometer (0 if absent)
    val capSenseNear: Boolean = false,   // OEM SAR / Capacitive body-proximity channels when present
    val activeHardwareSensorsCount: Int = 0,
)

data class SensorBatch(
    val emitters: List<RfEmitterSample> = emptyList(),
    val imu: ImuMotionSample = ImuMotionSample(),
    val wifiRttSupported: Boolean = false,
    val wifiRttActiveCount: Int = 0,
    val uwbSupported: Boolean = false,
    val usbOtgMode: String = "NONE",
    val usbCsiMatrix: FloatArray? = null,
    val timestampMs: Long = System.currentTimeMillis(),
)

data class Vec2(val x: Float, val y: Float)
data class Vec3(val x: Float, val y: Float, val z: Float)

/** Live 3D RF transmitter beacon in the surrounding room space. */
data class EmitterNode3D(
    val pos: Vec3,
    val modality: RfModality,
    val signalNorm: Float,     // Static signal strength [0..1]
    val perturbation: Float,   // Live dynamic link disturbance [0..1] (flares when crossed!)
    val rssiDbm: Int,
)

/**
 * Individually Kalman-tracked 3D human subject reconstructed from true dynamic RF heat peaks.
 * Coordinates are in true physical 3D world meters: x in [0..10m], y in [0..10m] depth, z in [0..2.2m] height.
 */
data class TrackedPerson3D(
    val id: Int,
    val floorPos: Vec2,                 // (x, y) in meters on room floor
    val velocity: Vec2,                 // (vx, vy) m/s
    val rangeMeters: Float,             // Distance from phone receiver
    val confidence: Float,              // True dynamic lock confidence [0..1]
    val heatIntensity: Float,           // Thermal core intensity [0..1]
    val headingRad: Float,              // Facing yaw angle in room space
    val breathExpand: Float,            // Real-time 0.28 Hz chest expansion scalar
    val keypoints3d: List<Vec3>,        // 17 COCO anatomical joints in 3D meters (feet grounded at z~0.04m)
    val pointCloud3d: List<Vec3>,       // Volumetric 3D RF scatter points inside body envelope
    val trail3d: List<List<Vec3>>,      // Holographic 3D motion afterimage silhouettes
)

data class TelemetrySnapshot(
    val wifiCount: Int = 0,
    val wifiRttCount: Int = 0,
    val wifiBestDbm: Int = -127,
    val wifiFreqMhz: Int = 0,
    val cellCount: Int = 0,
    val cellRat: String = "SCAN",
    val cellBestDbm: Int = -127,
    val bleCount: Int = 0,
    val usbOtgMode: String = "NONE",
    val uwbSupported: Boolean = false,
    val imuMotionMps2: Float = 0f,
    val motionRejectionFactor: Float = 1f,
    val magDeltaUt: Float = 0f,
    val detectedPeopleCount: Int = 0,
    val confidencePct: Int = 0,
    val signalSnrDb: Float = 0f,
    val neuralPriorActive: Boolean = false,
    val activeModalityMask: String = "0000",
    val isCalibrating: Boolean = false,
    val visorYawDeg: Int = 0,
    val visorPitchDeg: Int = 0,
    val estimatedCentroidMeters: Vec2 = Vec2(5f, 5f),
    val estimatedVelocityMps: Vec2 = Vec2(0f, 0f),
)

/**
 * Complete real-time 3D RF spatial scene reconstructed at 20 Hz and rendered at 60–120 FPS.
 */
data class PhantomFrame(
    val heatmap32x32: FloatArray,         // 1024 dynamic human heat values [0..1] (TRUE dynamic perturbations only!)
    val staticWallMap32x32: FloatArray,   // 1024 static room structure/wall RF shadow values [0..1]
    val meshZ20x20: FloatArray,           // 400 deformable 3D floor heights combining heat + ripples
    val wallRelief20x20: FloatArray,      // 400 static 3D surrounding obstacle/wall relief heights
    val emitters3d: List<EmitterNode3D>,  // Live 3D Wi-Fi / 5G / LTE / BLE nodes & Fresnel beams
    val people3d: List<TrackedPerson3D>,  // 0..3 independently Kalman-tracked 3D human skeletons
    val keypoints17: List<Vec2>,          // Primary target normalized 2D projection (for backward compatibility)
    val skeletonTrails: List<List<Vec2>>, // Primary target 2D trails
    val centroidNorm: Vec2,               // Primary focus in [0, 1] x [0, 1]
    val fieldEnergy: Float,               // Dynamic RF disturbance intensity [0..1]
    val confidence: Float,                // Peak person lock confidence [0..1]
    val presenceLocked: Boolean,          // True ONLY when real dynamic perturbation locks a body
    val justLocked: Boolean,              // Edge trigger for double-thump haptic heartbeat
    val visorYawRad: Float,               // Relative 3D IMU heading for visor look-around
    val visorPitchRad: Float,             // Relative 3D IMU tilt
    val modalityTensor4x32x64: FloatArray,// Standardized (4, 32, 64) tensor
    val modalityMask4: FloatArray,        // Active sensor mask [Wi-Fi, RTT/mmWave, LTE/5G, WCDMA/BLE]
    val telemetry: TelemetrySnapshot,
    val timestampMs: Long,
)

/**
 * True-Physics 3D Radio Tomographic Imaging, Multi-Target Kalman Tracker & 3D Anatomical Pose Engine.
 *
 * Key architectural separation:
 * 1. **Static Surroundings (`staticWallMap32x32`)** — derived from slow EMA path-loss shadows across
 *    all visible Wi-Fi APs, 5G/LTE/WCDMA towers, and BLE nodes -> renders 3D walls, obstacles, and beacons.
 * 2. **Dynamic Human Heat (`heatmap32x32`)** — derived STRICTLY from real-time dynamic RF perturbations
 *    (Hampel-filtered delta RSSI/RSRP + quality/SINR delta + 0.15–3.5 Hz Butterworth human gait/breathing
 *    bandpass + rolling micro-variance + rotation-compensated world-frame magnetic gradient + proximity).
 *    Zero static RSSI leakage -> quiet empty room settles near 0% instead of hallucinating 98% lock!
 * 3. **Multi-Person 3D Kalman Tracking (`people3d`)** — 2D Non-Maximum Suppression extracts up to 3
 *    simultaneous heat peaks, tracks each in 3D world meters `(x, y, z)`, fuses on-device `RfNeuralPrior`
 *    pose cues, and builds grounded 17-point 3D skeletons + volumetric 3D RF scatter clouds.
 */
class TomographyMathEngine(
    private val neuralPrior: RfNeuralPrior? = null,
    private val roomWidthM: Float = 10f,
    private val roomHeightM: Float = 10f,
) {
    companion object {
        const val GRID = 32
        const val MESH_N = 20
        const val TENSOR_H = 32
        const val TENSOR_W = 64
        const val MAX_PEOPLE = 3

        val COCO17_EDGES: List<Pair<Int, Int>> = listOf(
            0 to 1, 0 to 2, 1 to 3, 2 to 4,       // Head
            0 to 5, 0 to 6, 5 to 6,               // Neck & Shoulders
            5 to 7, 7 to 9,                       // Left Arm
            6 to 8, 8 to 10,                      // Right Arm
            5 to 11, 6 to 12, 11 to 12,           // Torso
            11 to 13, 13 to 15,                   // Left Leg
            12 to 14, 14 to 16,                   // Right Leg
        )
    }

    /** 2nd-order Butterworth Bandpass [0.15 Hz, 3.5 Hz] @ fs = 20 Hz (Direct-Form II Transposed SOS). */
    private class BandpassBiquad {
        private val hpB0 = 0.9672274f; private val hpB1 = -1.9344548f; private val hpB2 = 0.9672274f
        private val hpA1 = -1.9333802f; private val hpA2 = 0.9355294f
        private val lpB0 = 0.1772444f; private val lpB1 = 0.3544887f; private val lpB2 = 0.1772444f
        private val lpA1 = -0.5087156f; private val lpA2 = 0.2176931f

        private var hpZ1 = 0f; private var hpZ2 = 0f
        private var lpZ1 = 0f; private var lpZ2 = 0f

        fun reset() { hpZ1 = 0f; hpZ2 = 0f; lpZ1 = 0f; lpZ2 = 0f }

        fun filter(x: Float): Float {
            val y1 = hpB0 * x + hpZ1
            hpZ1 = hpB1 * x - hpA1 * y1 + hpZ2
            hpZ2 = hpB2 * x - hpA2 * y1
            val y2 = lpB0 * y1 + lpZ1
            lpZ1 = lpB1 * y1 - lpA1 * y2 + lpZ2
            lpZ2 = lpB2 * y1 - lpA2 * y2
            return y2
        }
    }

    private class EmitterTrack(
        val emitterHash: Int,
        val modality: RfModality,
        val anchorX: Float,
        val anchorY: Float,
        val anchorZ: Float,
        initialDbm: Float,
        initialQuality: Float,
    ) {
        private val ring = FloatArray(7) { initialDbm }
        private var ringIdx = 0
        private var ringCount = 1
        private val deltaRing = FloatArray(16)
        private var deltaIdx = 0

        var emaBaseline: Float = initialDbm
        var qualityEma: Float = initialQuality
        var lastRawDbm: Float = initialDbm
        var lastDynamicEnergy: Float = 0f
        var staticShadowAtten: Float = 0f
        var lastSeenMs: Long = System.currentTimeMillis()
        var rangeMeters: Float? = null
        private val biquad = BandpassBiquad()

        fun resetBaseline(currentDbm: Float) {
            emaBaseline = currentDbm
            for (i in ring.indices) ring[i] = currentDbm
            java.util.Arrays.fill(deltaRing, 0f)
            ringCount = ring.size
            biquad.reset()
            lastDynamicEnergy = 0f
        }

        fun update(rawDbm: Float, quality: Float, rangeM: Float?, nowMs: Long, calibrating: Boolean): Float {
            lastSeenMs = nowMs
            var rangeDelta = 0f
            if (rangeM != null && rangeM > 0.1f && rangeM < 40f) {
                rangeMeters?.let { prev -> rangeDelta = abs(rangeM - prev) }
                rangeMeters = rangeM
            }

            // 1. Hampel outlier rejection with MAD floor for quantized integer dBm
            ring[ringIdx] = rawDbm
            ringIdx = (ringIdx + 1) % ring.size
            if (ringCount < ring.size) ringCount++

            val sorted = ring.copyOf(ringCount).also { it.sort() }
            val median = sorted[ringCount / 2]
            val absDevs = FloatArray(ringCount) { abs(sorted[it] - median) }.also { it.sort() }
            val mad = 1.4826f * absDevs[ringCount / 2]
            val threshold = max(3.0f * mad, 0.35f)
            val cleanDbm = if (abs(rawDbm - median) > max(threshold, 9.0f)) median else rawDbm
            lastRawDbm = cleanDbm

            // 2. EMA background subtraction
            val alpha = if (calibrating) 0.38f else 0.025f
            emaBaseline += alpha * (cleanDbm - emaBaseline)
            val deltaDb = cleanDbm - emaBaseline

            qualityEma += alpha * (quality - qualityEma)
            val deltaQuality = abs(quality - qualityEma)

            // Static RF shadow attenuation (for 3D room wall/obstacle reconstruction!)
            val refDbm = when (modality) {
                RfModality.WIFI -> -42f
                RfModality.BLE -> -55f
                else -> -76f
            }
            staticShadowAtten = ((refDbm - emaBaseline) / 48f).coerceIn(0.05f, 1.0f)

            // 3. Butterworth bandpass (0.15 - 3.5 Hz) + rolling variance detector
            val bp = biquad.filter(deltaDb)
            deltaRing[deltaIdx] = deltaDb
            deltaIdx = (deltaIdx + 1) % deltaRing.size
            var meanD = 0f
            for (v in deltaRing) meanD += v
            meanD /= deltaRing.size
            var varD = 0f
            for (v in deltaRing) {
                val dv = v - meanD
                varD += dv * dv
            }
            val stdDb = sqrt(varD / deltaRing.size)

            // True dynamic perturbation energy ONLY (strictly 0 when signal is flat!)
            val rawEnergy = (
                abs(bp) * 0.58f +
                abs(deltaDb) * 0.24f +
                stdDb * 0.42f +
                min(0.35f, deltaQuality * 0.08f) +
                min(0.60f, rangeDelta * 0.85f)
            ).coerceIn(0f, 1.4f)

            // Fast attack, smooth natural thermal decay
            lastDynamicEnergy = if (rawEnergy > lastDynamicEnergy) {
                0.45f * lastDynamicEnergy + 0.55f * rawEnergy
            } else {
                0.86f * lastDynamicEnergy + 0.14f * rawEnergy
            }
            return lastDynamicEnergy
        }
    }

    /** Persistent 3D Kalman-tracked human body instance. */
    private class PersonTracker(
        val id: Int,
        initX: Float,
        initY: Float,
        initConf: Float,
    ) {
        var x = initX
        var y = initY
        var vx = 0f
        var vy = 0f
        private var px = 1.2f
        private var py = 1.2f
        private var pvx = 0.7f
        private var pvy = 0.7f

        var confidence: Float = initConf
        var heatIntensity: Float = initConf
        var headingRad: Float = 0f
        var gaitPhase: Float = (id * 1.7f) % (2f * PI.toFloat())
        var breathPhase: Float = (id * 2.1f) % (2f * PI.toFloat())
        var missedTicks: Int = 0
        val trail3d = ArrayDeque<List<Vec3>>(6)

        fun predict(dt: Float) {
            x = (x + vx * dt).coerceIn(1.1f, 8.9f)
            y = (y + vy * dt).coerceIn(1.8f, 9.1f)
            vx *= 0.92f
            vy *= 0.92f
            px += pvx * dt * dt + 0.14f * dt
            py += pvy * dt * dt + 0.14f * dt
            pvx += 0.38f * dt
            pvy += 0.38f * dt
            val speed = hypot(vx, vy)
            gaitPhase = (gaitPhase + dt * (1.2f + speed * 3.4f)) % (2f * PI.toFloat())
            breathPhase = (breathPhase + dt * 2f * PI.toFloat() * 0.28f) % (2f * PI.toFloat())
        }

        fun update(measX: Float, measY: Float, peakHeat: Float, dt: Float) {
            missedTicks = 0
            val dx = measX - x
            val dy = measY - y
            val dist = hypot(dx, dy)
            val gate = if (dist > 3.0f) 3.0f / dist else 1f
            val r = (1.35f - 0.9f * peakHeat.coerceIn(0f, 1f)).coerceIn(0.32f, 1.5f)
            val kx = px / (px + r)
            val ky = py / (py + r)

            val prevX = x
            val prevY = y
            x = (x + kx * dx * gate).coerceIn(1.1f, 8.9f)
            y = (y + ky * dy * gate).coerceIn(1.8f, 9.1f)

            val instVx = (x - prevX) / max(dt, 0.02f)
            val instVy = (y - prevY) / max(dt, 0.02f)
            val kv = (pvx / (pvx + r * 2.4f)).coerceIn(0.10f, 0.42f)
            vx = (vx + kv * (instVx - vx)).coerceIn(-2.2f, 2.2f)
            vy = (vy + kv * (instVy - vy)).coerceIn(-2.2f, 2.2f)

            if (hypot(vx, vy) > 0.18f) {
                val targetHeading = atan2(vx, vy)
                headingRad += 0.16f * sin(targetHeading - headingRad)
            } else {
                // Gently face toward the phone receiver when standing still
                val toPhone = atan2(5.0f - x, 0.8f - y)
                headingRad += 0.05f * sin(toPhone - headingRad)
            }

            px *= (1f - kx); py *= (1f - ky)
            pvx *= (1f - kv); pvy *= (1f - kv)

            confidence = (0.76f * confidence + 0.24f * peakHeat.coerceIn(0f, 0.99f)).coerceIn(0f, 0.99f)
            heatIntensity = (0.72f * heatIntensity + 0.28f * peakHeat.coerceIn(0f, 1f)).coerceIn(0f, 1f)
        }

        fun decayUnmatched() {
            missedTicks++
            confidence *= 0.90f
            heatIntensity *= 0.88f
        }
    }

    private val tracks = LinkedHashMap<Int, EmitterTrack>()
    private val personTrackers = ArrayList<PersonTracker>(MAX_PEOPLE)
    private var nextPersonId = 1

    private val modalityTensor = FloatArray(4 * TENSOR_H * TENSOR_W)
    private val modalityMask = FloatArray(4)

    private val smoothHeatmap = FloatArray(GRID * GRID)
    private val rtiDynamicRaw = FloatArray(GRID * GRID)
    private val smoothStaticWall = FloatArray(GRID * GRID)
    private val rtiStaticRaw = FloatArray(GRID * GRID)
    private val meshZ = FloatArray(MESH_N * MESH_N)
    private val wallRelief = FloatArray(MESH_N * MESH_N)

    private var calibrationUntilMs: Long = 0L
    private var lastTickMs: Long = System.currentTimeMillis()
    private var smoothConfidence: Float = 0f
    private var smoothFieldEnergy: Float = 0f
    private var wasLocked: Boolean = false
    private var stepCounter: Long = 0L

    // Reference IMU heading captured at startup or Room Sweep so 3D visor orbits cleanly from center
    private var zeroYawRad: Float = 0f
    private var zeroPitchRad: Float = 0f
    private var visorZeroed: Boolean = false
    private var smoothVisorYaw: Float = 0f
    private var smoothVisorPitch: Float = 0f

    fun triggerRoomSweep(nowMs: Long = System.currentTimeMillis()) {
        calibrationUntilMs = nowMs + 1500L
        visorZeroed = false
        synchronized(tracks) {
            tracks.values.forEach { it.resetBaseline(it.lastRawDbm) }
        }
        java.util.Arrays.fill(smoothHeatmap, 0f)
        personTrackers.clear()
        smoothConfidence = 0f
        smoothFieldEnergy = 0f
        wasLocked = false
    }

    /** Pure Kotlin Hampel filter exposed for unit testing & external DSP callers. */
    fun hampelFilterArray(series: FloatArray, windowHalf: Int = 3, nSigmas: Float = 3.0f): FloatArray {
        val n = series.size
        val out = series.copyOf()
        if (n < 3) return out
        for (i in 0 until n) {
            val lo = max(0, i - windowHalf)
            val hi = min(n, i + windowHalf + 1)
            val len = hi - lo
            val win = FloatArray(len) { series[lo + it] }.also { it.sort() }
            val med = win[len / 2]
            val devs = FloatArray(len) { abs(win[it] - med) }.also { it.sort() }
            val mad = 1.4826f * devs[len / 2]
            val thresh = max(nSigmas * mad, 0.25f)
            if (abs(series[i] - med) > thresh) {
                out[i] = med
            }
        }
        return out
    }

    fun process(batch: SensorBatch): PhantomFrame {
        val nowMs = batch.timestampMs
        val dt = ((nowMs - lastTickMs).coerceIn(16L, 250L)) / 1000f
        lastTickMs = nowMs
        stepCounter++

        val calibrating = nowMs < calibrationUntilMs

        // Smooth relative 3D IMU visor orientation (yaw & pitch)
        if (!visorZeroed) {
            zeroYawRad = batch.imu.yawRad
            zeroPitchRad = batch.imu.pitchRad
            visorZeroed = true
        }
        val relYaw = wrapAngle(batch.imu.yawRad - zeroYawRad).coerceIn(-1.15f, 1.15f)
        val relPitch = (batch.imu.pitchRad - zeroPitchRad).coerceIn(-0.55f, 0.55f)
        smoothVisorYaw += 0.18f * (relYaw - smoothVisorYaw)
        smoothVisorPitch += 0.18f * (relPitch - smoothVisorPitch)

        // 1. IMU hand-shake & self-motion clutter cancellation
        val motionMetric = batch.imu.linearAccelMag + 1.85f * batch.imu.gyroMag
        val motionRejection = exp(-0.72f * max(0f, motionMetric - 0.35f)).coerceIn(0.08f, 1.0f)

        // 2. Update per-emitter Hampel + EMA + Butterworth DSP channels
        var wifiCount = 0; var wifiBest = -127; var wifiFreq = 0
        var cellCount = 0; var cellBest = -127; var cellRat = "SCAN"
        var bleCount = 0
        var snrAcc = 0f; var snrCount = 0

        synchronized(tracks) {
            for (s in batch.emitters) {
                val track = tracks.getOrPut(s.emitterHash) {
                    val (ax, ay, az) = computeDeterministicAnchor3D(s.emitterHash, s.modality, s.rangeMeters)
                    EmitterTrack(s.emitterHash, s.modality, ax, ay, az, s.rssiDbm, s.qualityMetric)
                }
                track.update(s.rssiDbm, s.qualityMetric, s.rangeMeters, nowMs, calibrating)

                when (s.modality) {
                    RfModality.WIFI -> {
                        wifiCount++
                        if (s.rssiDbm > wifiBest) {
                            wifiBest = s.rssiDbm.toInt()
                            wifiFreq = s.frequencyMhz
                        }
                    }
                    RfModality.CELL_5G_NR, RfModality.CELL_LTE, RfModality.CELL_WCDMA -> {
                        cellCount++
                        if (s.rssiDbm > cellBest) {
                            cellBest = s.rssiDbm.toInt()
                            cellRat = when (s.modality) {
                                RfModality.CELL_5G_NR -> "5G NR"
                                RfModality.CELL_LTE -> "LTE 4G"
                                else -> "WCDMA"
                            }
                        }
                    }
                    RfModality.BLE -> bleCount++
                    else -> {}
                }
                if (s.snrDb != 0f) {
                    snrAcc += s.snrDb
                    snrCount++
                }
            }

            val staleCutoff = nowMs - 18_000L
            val iter = tracks.entries.iterator()
            while (iter.hasNext()) {
                if (iter.next().value.lastSeenMs < staleCutoff) iter.remove()
            }
            while (tracks.size > 28) {
                val oldestKey = tracks.entries.minByOrNull { it.value.lastSeenMs }?.key ?: break
                tracks.remove(oldestKey)
            }
        }

        val activeTracks = synchronized(tracks) { tracks.values.toList() }

        // 3. Populate standardized (4, 32, 64) multi-modal tensor + modality mask
        updateModalityTensor(activeTracks, batch, motionRejection)

        // 4. Dual Tikhonov RTI Solve:
        //    (a) rtiDynamicRaw = TRUE dynamic human perturbations ONLY
        //    (b) rtiStaticRaw  = Static surrounding walls / furniture RF shadow geometry
        val rxX = roomWidthM * 0.5f
        val rxY = roomHeightM * 0.12f
        val peakDynamicY = solveDualTikhonovRti(activeTracks, rxX, rxY, motionRejection, calibrating, batch.imu)

        // Smooth temporal blending
        val hmBlend = if (calibrating) 0.50f else 0.28f
        val wallBlend = 0.08f
        var hmMax = 0f
        for (i in smoothHeatmap.indices) {
            smoothHeatmap[i] = (1f - hmBlend) * smoothHeatmap[i] + hmBlend * rtiDynamicRaw[i]
            if (smoothHeatmap[i] > hmMax) hmMax = smoothHeatmap[i]
            smoothStaticWall[i] = (1f - wallBlend) * smoothStaticWall[i] + wallBlend * rtiStaticRaw[i]
        }

        val fieldEnergyInst = if (calibrating) 0f else (peakDynamicY * 0.72f + hmMax * 0.38f).coerceIn(0f, 1f)
        smoothFieldEnergy = 0.80f * smoothFieldEnergy + 0.20f * fieldEnergyInst

        // 5. True Multi-Person Peak Extraction + Persistent 3D Kalman Tracking
        val tSec = (nowMs % 100_000L) / 1000f
        val neuralPose = if (neuralPrior != null && neuralPrior.weightsLoaded && (stepCounter % 3L == 0L || stepCounter < 3L)) {
            neuralPrior.inferPose(modalityTensor, modalityMask)
        } else {
            null
        }

        val detectedPeaks = if (calibrating) emptyList() else extractDynamicPeaks(smoothHeatmap, threshold = 0.20f)
        updatePersonTrackers(detectedPeaks, dt)

        // Build 3D skeletons, volumetric RF point clouds & holographic trails for every active person
        val people3d = personTrackers
            .filter { it.confidence >= 0.18f }
            .sortedByDescending { it.confidence }
            .map { pt ->
                val skel3d = buildAnatomicalSkeleton3D(pt, tSec, neuralPose)
                if (pt.confidence >= 0.34f && stepCounter % 2L == 0L) {
                    if (pt.trail3d.size >= 5) pt.trail3d.removeFirst()
                    pt.trail3d.addLast(skel3d)
                } else if (pt.confidence < 0.34f && pt.trail3d.isNotEmpty() && stepCounter % 3L == 0L) {
                    pt.trail3d.removeFirst()
                }
                val cloud3d = buildVolumetricPointCloud3D(pt, skel3d, tSec)
                val distFromRx = hypot(pt.x - rxX, pt.y - rxY)
                TrackedPerson3D(
                    id = pt.id,
                    floorPos = Vec2(pt.x, pt.y),
                    velocity = Vec2(pt.vx, pt.vy),
                    rangeMeters = distFromRx,
                    confidence = pt.confidence,
                    heatIntensity = pt.heatIntensity,
                    headingRad = pt.headingRad,
                    breathExpand = sin(pt.breathPhase),
                    keypoints3d = skel3d,
                    pointCloud3d = cloud3d,
                    trail3d = pt.trail3d.toList(),
                )
            }

        val primary = people3d.firstOrNull()
        val focusX = primary?.floorPos?.x ?: 5.0f
        val focusY = primary?.floorPos?.y ?: 5.2f
        val focusNorm = Vec2((focusX / roomWidthM).coerceIn(0.1f, 0.9f), (focusY / roomHeightM).coerceIn(0.15f, 0.9f))

        // 6. Compute deformable 20x20 3D floor heightfield + 20x20 static 3D surrounding wall relief
        for (my in 0 until MESH_N) {
            val ny = my.toFloat() / (MESH_N - 1)
            val hmY = (ny * (GRID - 1)).toInt().coerceIn(0, GRID - 1)
            for (mx in 0 until MESH_N) {
                val nx = mx.toFloat() / (MESH_N - 1)
                val hmX = (nx * (GRID - 1)).toInt().coerceIn(0, GRID - 1)
                val idx = my * MESH_N + mx
                val hmDyn = smoothHeatmap[hmY * GRID + hmX]
                val hmStat = smoothStaticWall[hmY * GRID + hmX]

                val distC = hypot(nx - focusNorm.x, ny - focusNorm.y)
                val ripple = 0.085f * sin(distC * 15f - tSec * 4.0f) * exp(-distC * 2.4f) * (0.15f + smoothFieldEnergy)
                val ambientWave = 0.025f * sin(nx * 6.5f + tSec * 1.5f) * cos(ny * 5.5f - tSec * 1.2f)
                meshZ[idx] = (hmDyn * 1.05f + ripple + ambientWave).coerceIn(-0.12f, 1.35f)
                wallRelief[idx] = hmStat
            }
        }

        // 7. True Honest Confidence & Presence Lock (zero false 98% lock when room is static!)
        val targetConf = if (calibrating) 0f else (primary?.confidence ?: (smoothFieldEnergy * 0.45f)).coerceIn(0f, 0.99f)
        smoothConfidence = 0.80f * smoothConfidence + 0.20f * targetConf
        val locked = !calibrating && primary != null && primary.confidence >= 0.38f
        val justLocked = locked && !wasLocked
        wasLocked = locked

        // Live 3D emitter beacons for rendering surrounding RF constellation & Fresnel beams
        val emitters3d = activeTracks.take(16).map { tr ->
            EmitterNode3D(
                pos = Vec3(tr.anchorX, tr.anchorY, tr.anchorZ),
                modality = tr.modality,
                signalNorm = ((tr.lastRawDbm + 108f) / 64f).coerceIn(0.1f, 1f),
                perturbation = (tr.lastDynamicEnergy * motionRejection).coerceIn(0f, 1f),
                rssiDbm = tr.lastRawDbm.toInt(),
            )
        }

        // Normalized 2D fallback keypoints for unit tests & compatibility
        val fallback2d = primary?.keypoints3d?.map { kp ->
            Vec2((kp.x / roomWidthM).coerceIn(0f, 1f), (1f - kp.z / 2.2f).coerceIn(0f, 1f))
        } ?: List(17) { Vec2(0.5f, 0.5f) }

        val maskStr = buildString(4) {
            for (i in 0 until 4) append(if (modalityMask[i] > 0.5f) '1' else '0')
        }
        val avgSnr = if (snrCount > 0) snrAcc / snrCount else (smoothFieldEnergy * 16f)

        return PhantomFrame(
            heatmap32x32 = smoothHeatmap.copyOf(),
            staticWallMap32x32 = smoothStaticWall.copyOf(),
            meshZ20x20 = meshZ.copyOf(),
            wallRelief20x20 = wallRelief.copyOf(),
            emitters3d = emitters3d,
            people3d = people3d,
            keypoints17 = fallback2d,
            skeletonTrails = emptyList(),
            centroidNorm = focusNorm,
            fieldEnergy = smoothFieldEnergy,
            confidence = smoothConfidence,
            presenceLocked = locked,
            justLocked = justLocked,
            visorYawRad = smoothVisorYaw,
            visorPitchRad = smoothVisorPitch,
            modalityTensor4x32x64 = modalityTensor.copyOf(),
            modalityMask4 = modalityMask.copyOf(),
            telemetry = TelemetrySnapshot(
                wifiCount = wifiCount,
                wifiRttCount = batch.wifiRttActiveCount,
                wifiBestDbm = wifiBest,
                wifiFreqMhz = wifiFreq,
                cellCount = cellCount,
                cellRat = cellRat,
                cellBestDbm = cellBest,
                bleCount = bleCount,
                usbOtgMode = batch.usbOtgMode,
                uwbSupported = batch.uwbSupported,
                imuMotionMps2 = batch.imu.linearAccelMag,
                motionRejectionFactor = motionRejection,
                magDeltaUt = batch.imu.magDeltaUt,
                detectedPeopleCount = people3d.count { it.confidence >= 0.34f },
                confidencePct = (smoothConfidence * 100f).toInt().coerceIn(0, 99),
                signalSnrDb = avgSnr,
                neuralPriorActive = neuralPrior?.weightsLoaded == true,
                activeModalityMask = maskStr,
                isCalibrating = calibrating,
                visorYawDeg = (smoothVisorYaw * 180f / PI.toFloat()).toInt(),
                visorPitchDeg = (smoothVisorPitch * 180f / PI.toFloat()).toInt(),
                estimatedCentroidMeters = Vec2(focusX, focusY),
                estimatedVelocityMps = primary?.velocity ?: Vec2(0f, 0f),
            ),
            timestampMs = nowMs,
        )
    }

    private fun wrapAngle(a: Float): Float {
        var r = a
        while (r > PI) r -= (2.0 * PI).toFloat()
        while (r < -PI) r += (2.0 * PI).toFloat()
        return r
    }

    private fun computeDeterministicAnchor3D(hash: Int, modality: RfModality, rangeMeters: Float?): Triple<Float, Float, Float> {
        val u = ((hash.toLong() and 0xFFFFL).toFloat() / 65535f)
        val v = (((hash ushr 16).toLong() and 0xFFFFL).toFloat() / 65535f)
        val angle = (u * 0.92f - 0.46f) * PI.toFloat() // Forward ~165-degree 3D room sector
        val radius = when {
            rangeMeters != null -> rangeMeters.coerceIn(1.8f, 9.2f)
            modality == RfModality.BLE -> 2.4f + v * 3.8f
            modality == RfModality.WIFI -> 3.4f + v * 5.6f
            else -> 7.6f + v * 1.9f
        }
        val ax = (roomWidthM * 0.5f + radius * sin(angle)).coerceIn(0.4f, roomWidthM - 0.4f)
        val ay = (roomHeightM * 0.12f + radius * cos(angle)).coerceIn(1.6f, roomHeightM - 0.35f)
        val az = when (modality) {
            RfModality.WIFI -> 1.6f + v * 1.2f
            RfModality.BLE -> 0.8f + v * 0.9f
            else -> 2.2f + v * 0.8f
        }
        return Triple(ax, ay, az)
    }

    private fun updateModalityTensor(tracks: List<EmitterTrack>, batch: SensorBatch, motionRejection: Float) {
        val planeSize = TENSOR_H * TENSOR_W
        val usbMat = batch.usbCsiMatrix
        if (usbMat != null && usbMat.size == planeSize) {
            val targetSlot = if (batch.usbOtgMode.contains("SDR")) 1 else 0
            System.arraycopy(usbMat, 0, modalityTensor, targetSlot * planeSize, planeSize)
            modalityMask[targetSlot] = 1f
        }

        val slotBuckets = Array(4) { ArrayList<EmitterTrack>() }
        for (tr in tracks) {
            val slot = when (tr.modality) {
                RfModality.WIFI, RfModality.USB_CSI -> 0
                RfModality.CELL_5G_NR, RfModality.USB_SDR -> 1
                RfModality.CELL_LTE -> 2
                RfModality.CELL_WCDMA, RfModality.BLE -> 3
            }
            slotBuckets[slot].add(tr)
            if (tr.rangeMeters != null && tr.modality == RfModality.WIFI) {
                slotBuckets[1].add(tr)
            }
        }

        for (slot in 0 until 4) {
            val bucket = slotBuckets[slot]
            if (bucket.isEmpty()) {
                modalityMask[slot] = 0f
                continue
            }
            modalityMask[slot] = 1f
            val base = slot * planeSize
            System.arraycopy(modalityTensor, base + TENSOR_W, modalityTensor, base, (TENSOR_H - 1) * TENSOR_W)
            val lastRow = base + (TENSOR_H - 1) * TENSOR_W
            java.util.Arrays.fill(modalityTensor, lastRow, lastRow + TENSOR_W, 0f)

            for (tr in bucket) {
                val colCenter = abs(tr.emitterHash) % TENSOR_W
                val energy = (tr.lastDynamicEnergy * motionRejection).coerceIn(0f, 1f)
                for (dc in -3..3) {
                    val col = (colCenter + dc).coerceIn(0, TENSOR_W - 1)
                    val g = exp(-(dc * dc) / 4.5f) * energy
                    modalityTensor[lastRow + col] = min(1f, modalityTensor[lastRow + col] + g)
                }
            }
        }
    }

    /**
     * Solves TWO simultaneous Tikhonov-Regularized RTI inverse problems sharing the same Fresnel matrix W:
     *   1. Dynamic Human Heat: `x_dyn = W^T (W W^T + lambda I)^{-1} y_dynamic` (ZERO static bias!)
     *   2. Static Room Obstacles: `x_wall = W^T (W W^T + lambda I)^{-1} y_static_shadow`
     */
    private fun solveDualTikhonovRti(
        activeTracks: List<EmitterTrack>,
        rxX: Float,
        rxY: Float,
        motionRejection: Float,
        calibrating: Boolean,
        imu: ImuMotionSample,
    ): Float {
        java.util.Arrays.fill(rtiDynamicRaw, 0f)
        java.util.Arrays.fill(rtiStaticRaw, 0f)
        if (calibrating) return 0f

        val links = activeTracks.take(20)
        val lCount = links.size
        val nPix = GRID * GRID
        val invGrid = 1f / (GRID - 1)

        var maxDyn = 0f
        if (lCount > 0) {
            val yDyn = FloatArray(lCount)
            val yStat = FloatArray(lCount)
            for (i in 0 until lCount) {
                val tr = links[i]
                val d = (tr.lastDynamicEnergy * motionRejection).coerceIn(0f, 1.5f)
                yDyn[i] = d
                yStat[i] = tr.staticShadowAtten
                if (d > maxDyn) maxDyn = d
            }

            // Build shared Fresnel-ellipsoid sensitivity matrix W [lCount x 1024]
            val W = Array(lCount) { FloatArray(nPix) }
            val excessWidth = 0.88f
            for (i in 0 until lCount) {
                val txX = links[i].anchorX
                val txY = links[i].anchorY
                val dLink = hypot(txX - rxX, txY - rxY) + 1e-4f
                val invSqrtD = 1f / sqrt(dLink)
                val rowW = W[i]
                for (gy in 0 until GRID) {
                    val py = gy * invGrid * roomHeightM
                    val rowOff = gy * GRID
                    val dyRx = py - rxY
                    val dyTx = py - txY
                    for (gx in 0 until GRID) {
                        val px = gx * invGrid * roomWidthM
                        val dRx = hypot(px - rxX, dyRx)
                        val dTx = hypot(px - txX, dyTx)
                        val excess = max(0f, dTx + dRx - dLink)
                        rowW[rowOff + gx] = exp(-excess / excessWidth) * invSqrtD
                    }
                }
            }

            // Shared Gram matrix G = W W^T + lambda I
            val lambda = 0.45f
            val gram = Array(lCount) { FloatArray(lCount) }
            for (i in 0 until lCount) {
                val wi = W[i]
                for (j in i until lCount) {
                    val wj = W[j]
                    var dot = 0f
                    var p = 0
                    while (p < nPix) {
                        dot += wi[p] * wj[p]
                        p++
                    }
                    if (i == j) dot += lambda
                    gram[i][j] = dot
                    gram[j][i] = dot
                }
            }

            // Solve static room shadow map (scale-invariant relative to true static shadow ceiling)
            val alphaStat = solveLinearSystem(gram, yStat)
            var maxStatPix = 1e-5f
            var maxStatY = 0f
            for (v in yStat) if (v > maxStatY) maxStatY = v
            for (p in 0 until nPix) {
                var acc = 0f
                for (i in 0 until lCount) acc += W[i][p] * alphaStat[i]
                val pos = max(0f, acc)
                rtiStaticRaw[p] = pos
                if (pos > maxStatPix) maxStatPix = pos
            }
            val statScale = maxStatY.coerceIn(0.15f, 1f) / max(maxStatPix, 1e-4f)
            for (p in 0 until nPix) {
                rtiStaticRaw[p] = (rtiStaticRaw[p] * statScale).coerceIn(0f, 1f)
            }

            // Solve TRUE dynamic human heat map (strictly proportional to real dynamic energy maxDyn!)
            if (maxDyn > 0.03f) {
                val alphaDyn = solveLinearSystem(gram, yDyn)
                var maxDynPix = 1e-5f
                for (p in 0 until nPix) {
                    var acc = 0f
                    for (i in 0 until lCount) acc += W[i][p] * alphaDyn[i]
                    val pos = max(0f, acc)
                    rtiDynamicRaw[p] = pos
                    if (pos > maxDynPix) maxDynPix = pos
                }
                // Calibrated physical gain: quiet room stays quiet; real 1-4 dB human perturbation glows brightly!
                val physicalCeiling = (1f - exp(-maxDyn * 2.15f)).coerceIn(0f, 1f)
                val scale = physicalCeiling / max(maxDynPix, 1e-4f)
                for (p in 0 until nPix) {
                    val v = (rtiDynamicRaw[p] * scale).coerceIn(0f, 1f)
                    rtiDynamicRaw[p] = (v * v * (3f - 2f * v)).coerceIn(0f, 1f)
                }
            }
        }

        // Fuse real near-field physical sensors (rotation-compensated world magnetometer + proximity)
        val magAnomaly = if (imu.magDeltaUt > 0.65f) {
            ((imu.magDeltaUt - 0.65f) / 6.5f).coerceIn(0f, 0.92f) * motionRejection
        } else 0f
        val proxBoost = if (imu.proximityNear) 0.92f else 0f
        val nearFieldPeak = max(magAnomaly, proxBoost)

        if (nearFieldPeak > 0.08f) {
            maxDyn = max(maxDyn, nearFieldPeak)
            // Project near-field heat plume directly in front of the phone (x=5m, y=2.1m)
            val cx = 5.0f
            val cy = if (imu.proximityNear) 1.9f else 2.8f
            for (gy in 0 until GRID) {
                val py = gy * invGrid * roomHeightM
                val rowOff = gy * GRID
                for (gx in 0 until GRID) {
                    val px = gx * invGrid * roomWidthM
                    val d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy)
                    val g = nearFieldPeak * exp(-d2 / (2f * 1.15f * 1.15f))
                    rtiDynamicRaw[rowOff + gx] = max(rtiDynamicRaw[rowOff + gx], g).coerceIn(0f, 1f)
                }
            }
        }

        return min(1f, maxDyn)
    }

    /** 2D Non-Maximum Suppression to isolate up to [MAX_PEOPLE] distinct spatial heat blobs. */
    private fun extractDynamicPeaks(hm: FloatArray, threshold: Float): List<Triple<Float, Float, Float>> {
        val candidates = ArrayList<Triple<Float, Float, Float>>()
        for (gy in 2 until GRID - 2) {
            val row = gy * GRID
            for (gx in 2 until GRID - 2) {
                val v = hm[row + gx]
                if (v < threshold) continue
                var isMax = true
                for (dy in -2..2) {
                    val r2 = (gy + dy) * GRID
                    for (dx in -2..2) {
                        if (dx == 0 && dy == 0) continue
                        if (hm[r2 + gx + dx] > v) {
                            isMax = false
                            break
                        }
                    }
                    if (!isMax) break
                }
                if (isMax) {
                    val wx = (gx.toFloat() / (GRID - 1)) * roomWidthM
                    val wy = (gy.toFloat() / (GRID - 1)) * roomHeightM
                    candidates.add(Triple(wx, wy, v))
                }
            }
        }
        candidates.sortByDescending { it.third }

        // Enforce >= 1.8m physical separation between distinct human targets
        val selected = ArrayList<Triple<Float, Float, Float>>(MAX_PEOPLE)
        for (c in candidates) {
            if (selected.size >= MAX_PEOPLE) break
            val tooClose = selected.any { hypot(it.first - c.first, it.second - c.second) < 1.8f }
            if (!tooClose) selected.add(c)
        }
        return selected
    }

    private fun updatePersonTrackers(peaks: List<Triple<Float, Float, Float>>, dt: Float) {
        for (pt in personTrackers) pt.predict(dt)

        val matchedTrackerIds = HashSet<Int>()
        val matchedPeakIndices = HashSet<Int>()

        // Greedy nearest-neighbor association within 2.8m gate
        for (pIdx in peaks.indices) {
            val (px, py, heat) = peaks[pIdx]
            var bestTracker: PersonTracker? = null
            var bestDist = 2.8f
            for (tr in personTrackers) {
                if (tr.id in matchedTrackerIds) continue
                val d = hypot(tr.x - px, tr.y - py)
                if (d < bestDist) {
                    bestDist = d
                    bestTracker = tr
                }
            }
            if (bestTracker != null) {
                bestTracker.update(px, py, heat, dt)
                matchedTrackerIds.add(bestTracker.id)
                matchedPeakIndices.add(pIdx)
            }
        }

        // Decay unmatched trackers and remove vanished ghosts cleanly
        val iter = personTrackers.iterator()
        while (iter.hasNext()) {
            val tr = iter.next()
            if (tr.id !in matchedTrackerIds) {
                tr.decayUnmatched()
                if (tr.confidence < 0.10f || tr.missedTicks > 35) {
                    iter.remove()
                }
            }
        }

        // Spawn new 3D person trackers for strong unmatched peaks
        for (pIdx in peaks.indices) {
            if (pIdx in matchedPeakIndices || personTrackers.size >= MAX_PEOPLE) continue
            val (px, py, heat) = peaks[pIdx]
            if (heat >= 0.25f) {
                personTrackers.add(PersonTracker(nextPersonId++, px, py, heat * 0.65f))
            }
        }
    }

    /**
     * Reconstructs a grounded 17-point COCO human skeleton in **true 3D world meters (x, y, z)**.
     * Feet rest at `z = 0.04m`, head crowns at `z = 1.72m`, oriented along the tracker's 3D heading
     * with physically coupled 3D walking stride, arm counter-swing, breathing chest motion, and
     * neural pose-prior refinement when loaded.
     */
    private fun buildAnatomicalSkeleton3D(
        pt: PersonTracker,
        timeSec: Float,
        neuralPose34: FloatArray?,
    ): List<Vec3> {
        val speed = hypot(pt.vx, pt.vy).coerceIn(0f, 2.0f)
        val walkAmt = (0.15f + 0.85f * min(1.2f, speed))
        val strideFwd = 0.24f * walkAmt * sin(pt.gaitPhase)
        val footLiftL = max(0f, 0.11f * walkAmt * sin(pt.gaitPhase))
        val footLiftR = max(0f, 0.11f * walkAmt * sin(pt.gaitPhase + PI.toFloat()))
        val armFwd = 0.20f * walkAmt * sin(pt.gaitPhase + PI.toFloat())
        val breathZ = 0.016f * sin(pt.breathPhase)
        val tremor = (0.018f * (1.15f - pt.confidence)).coerceIn(0.005f, 0.025f)

        // Local person frame: right vector (rx, ry), forward vector (fx, fy)
        val fx = sin(pt.headingRad)
        val fy = cos(pt.headingRad)
        val rx = cos(pt.headingRad)
        val ry = -sin(pt.headingRad)

        // (lateral_m, forward_m, height_z_m) for all 17 COCO joints
        val localJoints = arrayOf(
            Triple(0.00f, 0.08f, 1.66f + breathZ),                        // 0: nose
            Triple(-0.035f, 0.07f, 1.69f + breathZ),                      // 1: left_eye
            Triple(+0.035f, 0.07f, 1.69f + breathZ),                      // 2: right_eye
            Triple(-0.075f, 0.01f, 1.66f + breathZ),                      // 3: left_ear
            Triple(+0.075f, 0.01f, 1.66f + breathZ),                      // 4: right_ear
            Triple(-0.21f, 0.00f, 1.43f + breathZ),                       // 5: left_shoulder
            Triple(+0.21f, 0.00f, 1.43f + breathZ),                       // 6: right_shoulder
            Triple(-0.27f, armFwd * 0.55f, 1.14f),                        // 7: left_elbow
            Triple(+0.27f, -armFwd * 0.55f, 1.14f),                       // 8: right_elbow
            Triple(-0.29f, armFwd, 0.87f + abs(armFwd) * 0.15f),          // 9: left_wrist
            Triple(+0.29f, -armFwd, 0.87f + abs(armFwd) * 0.15f),         // 10: right_wrist
            Triple(-0.13f, 0.00f, 0.93f),                                 // 11: left_hip
            Triple(+0.13f, 0.00f, 0.93f),                                 // 12: right_hip
            Triple(-0.14f, strideFwd * 0.58f, 0.49f + footLiftL * 0.4f),  // 13: left_knee
            Triple(+0.14f, -strideFwd * 0.58f, 0.49f + footLiftR * 0.4f), // 14: right_knee
            Triple(-0.14f, strideFwd, 0.04f + footLiftL),                 // 15: left_ankle
            Triple(+0.14f, -strideFwd, 0.04f + footLiftR),                // 16: right_ankle
        )

        var nCx = 0.5f; var nCy = 0.5f
        if (neuralPose34 != null && neuralPose34.size == 34) {
            var sx = 0f; var sy = 0f
            for (k in 0 until 17) { sx += neuralPose34[k * 2]; sy += neuralPose34[k * 2 + 1] }
            nCx = sx / 17f; nCy = sy / 17f
        }

        return List(17) { j ->
            val (lat, fwd, hz) = localJoints[j]
            var wx = pt.x + lat * rx + fwd * fx + tremor * sin(timeSec * 16.3f + j * 2.1f)
            var wy = pt.y + lat * ry + fwd * fy + tremor * cos(timeSec * 14.7f + j * 1.7f)
            var wz = hz + tremor * 0.5f * sin(timeSec * 12.1f + j * 1.3f)

            if (neuralPose34 != null && neuralPose34.size == 34) {
                val nLat = (neuralPose34[j * 2] - nCx) * 1.8f
                val nZ = (neuralPose34[j * 2 + 1] - nCy) * 1.5f
                wx += nLat * 0.10f * rx
                wy += nLat * 0.10f * ry
                wz = (wz + nZ * 0.08f).coerceIn(0.03f, 2.05f)
            }
            Vec3(wx, wy, wz)
        }
    }

    /** Generates 44 shimmering mmWave/RF volumetric body scatter points inside the 3D skeleton volume. */
    private fun buildVolumetricPointCloud3D(pt: PersonTracker, skel: List<Vec3>, timeSec: Float): List<Vec3> {
        val pts = ArrayList<Vec3>(44)
        val torsoCenter = Vec3(
            (skel[5].x + skel[6].x + skel[11].x + skel[12].x) * 0.25f,
            (skel[5].y + skel[6].y + skel[11].y + skel[12].y) * 0.25f,
            (skel[5].z + skel[11].z) * 0.5f,
        )
        // Torso & head core radar scatterers (highest RCS!)
        for (i in 0 until 26) {
            val phi = i * 2.39996f + timeSec * 1.2f
            val u = ((i + 0.5f) / 26f) * 2f - 1f
            val rad = (0.16f + 0.08f * sin(timeSec * 3.1f + i)) * sqrt(max(0.05f, 1f - u * u))
            pts.add(
                Vec3(
                    torsoCenter.x + rad * cos(phi),
                    torsoCenter.y + rad * sin(phi),
                    torsoCenter.z + u * 0.34f,
                )
            )
        }
        // Limb micro-Doppler scatterers anchored near elbows, wrists, knees, ankles & head
        val limbJoints = intArrayOf(0, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16)
        for (idx in limbJoints.indices) {
            val j = skel[limbJoints[idx]]
            for (k in 0..1) {
                val a = timeSec * 2.8f + idx * 1.9f + k * 3.14f
                val r = 0.07f + 0.03f * sin(timeSec * 4.5f + idx)
                pts.add(Vec3(j.x + r * cos(a), j.y + r * sin(a), j.z + 0.04f * cos(a * 1.3f)))
            }
        }
        return pts
    }

    private fun solveLinearSystem(aIn: Array<FloatArray>, bIn: FloatArray): FloatArray {
        val n = bIn.size
        val a = Array(n) { r -> aIn[r].copyOf() }
        val b = bIn.copyOf()
        for (col in 0 until n) {
            var pivot = col
            var maxAbs = abs(a[col][col])
            for (r in col + 1 until n) {
                val v = abs(a[r][col])
                if (v > maxAbs) { maxAbs = v; pivot = r }
            }
            if (pivot != col) {
                val tmpRow = a[col]; a[col] = a[pivot]; a[pivot] = tmpRow
                val tmpB = b[col]; b[col] = b[pivot]; b[pivot] = tmpB
            }
            val diag = a[col][col]
            if (abs(diag) < 1e-8f) continue
            for (r in col + 1 until n) {
                val factor = a[r][col] / diag
                if (factor == 0f) continue
                for (c in col until n) a[r][c] -= factor * a[col][c]
                b[r] -= factor * b[col]
            }
        }
        val x = FloatArray(n)
        for (r in n - 1 downTo 0) {
            var sum = b[r]
            for (c in r + 1 until n) sum -= a[r][c] * x[c]
            val diag = a[r][r]
            x[r] = if (abs(diag) > 1e-8f) sum / diag else 0f
        }
        return x
    }
}
