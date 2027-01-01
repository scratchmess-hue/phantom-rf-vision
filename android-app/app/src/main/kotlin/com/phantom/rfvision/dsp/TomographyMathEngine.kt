package com.phantom.rfvision.dsp

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class RfEmitterSample(
    val emitterHash: Int,
    val modality: RfModality,
    val rssiDbm: Float,
    val frequencyMhz: Int,
    val snrDb: Float = 0f,
    val qualityMetric: Float = 0f,
    val rangeMeters: Float? = null,
    val timestampMs: Long = System.currentTimeMillis(),
)

enum class RfModality { WIFI, CELL_5G_NR, CELL_LTE, CELL_WCDMA, BLE, USB_CSI, USB_SDR }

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
    val lightShadowDelta: Float = 0f,
    val baroAltitudeDeltaM: Float = 0f,
    val capSenseNear: Boolean = false,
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

data class EmitterNode3D(
    val pos: Vec3,
    val modality: RfModality,
    val signalNorm: Float,
    val perturbation: Float,
    val rssiDbm: Int,
)

data class TrackedPerson3D(
    val id: Int,
    val floorPos: Vec2,
    val velocity: Vec2,
    val rangeMeters: Float,
    val confidence: Float,
    val heatIntensity: Float,
    val headingRad: Float,
    val breathExpand: Float,
    val keypoints3d: List<Vec3>,
    val pointCloud3d: List<Vec3>,
    val trail3d: List<List<Vec3>>,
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

data class PhantomFrame(
    val heatmap32x32: FloatArray,
    val staticWallMap32x32: FloatArray,
    val meshZ20x20: FloatArray,
    val wallRelief20x20: FloatArray,
    val emitters3d: List<EmitterNode3D>,
    val people3d: List<TrackedPerson3D>,
    val keypoints17: List<Vec2>,
    val skeletonTrails: List<List<Vec2>>,
    val centroidNorm: Vec2,
    val fieldEnergy: Float,
    val confidence: Float,
    val presenceLocked: Boolean,
    val justLocked: Boolean,
    val visorYawRad: Float,
    val visorPitchRad: Float,
    val modalityTensor4x32x64: FloatArray,
    val modalityMask4: FloatArray,
    val telemetry: TelemetrySnapshot,
    val timestampMs: Long,
)

/**
 * Honest RF Motion & Presence Gate (PHANTOM v7.0).
 * - Eliminates fake hashed 3D router coordinates and fake 17-joint RF skeletons.
 * - Uses Hampel + EMA + Butterworth [0.15–3.5 Hz] bandpass strictly to measure
 *   room-level RF motion energy (`fieldEnergy` & `presenceLocked`).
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
    }

    private class BandpassBiquad {
        private val hpB0 = 0.9672274f; private val hpB1 = -1.9344548f; private val hpB2 = 0.9672274f
        private val hpA1 = -1.9333802f; private val hpA2 = 0.9355294f
        private val lpB0 = 0.1772444f; private val lpB1 = 0.3544887f; private val lpB2 = 0.1772444f
        private val lpA1 = -0.5087156f; private val lpA2 = 0.2176931f
        private var hpZ1 = 0f; private var hpZ2 = 0f; private var lpZ1 = 0f; private var lpZ2 = 0f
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
        var lastSeenMs: Long = System.currentTimeMillis()
        var rangeMeters: Float? = null
        private val biquad = BandpassBiquad()

        fun resetBaseline(currentDbm: Float) {
            emaBaseline = currentDbm
            ring.fill(currentDbm)
            deltaRing.fill(0f)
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

            ring[ringIdx] = rawDbm
            ringIdx = (ringIdx + 1) % ring.size
            if (ringCount < ring.size) ringCount++

            val sorted = ring.copyOf(ringCount).also { it.sort() }
            val median = sorted[ringCount / 2]
            val absDevs = FloatArray(ringCount) { abs(sorted[it] - median) }.also { it.sort() }
            val mad = 1.4826f * absDevs[ringCount / 2]
            val cleanDbm = if (abs(rawDbm - median) > max(max(3.0f * mad, 0.35f), 9.0f)) median else rawDbm
            lastRawDbm = cleanDbm

            val alpha = if (calibrating) 0.38f else 0.025f
            emaBaseline += alpha * (cleanDbm - emaBaseline)
            val deltaDb = cleanDbm - emaBaseline
            qualityEma += alpha * (quality - qualityEma)
            val deltaQuality = abs(quality - qualityEma)

            val bp = biquad.filter(deltaDb)
            deltaRing[deltaIdx] = deltaDb
            deltaIdx = (deltaIdx + 1) % deltaRing.size
            var meanD = 0f
            for (v in deltaRing) meanD += v
            meanD /= deltaRing.size
            var varD = 0f
            for (v in deltaRing) { val dv = v - meanD; varD += dv * dv }
            val stdDb = sqrt(varD / deltaRing.size)

            val rawEnergy = (
                abs(bp) * 0.58f + abs(deltaDb) * 0.24f + stdDb * 0.42f +
                min(0.35f, deltaQuality * 0.08f) + min(0.60f, rangeDelta * 0.85f)
            ).coerceIn(0f, 1.4f)

            lastDynamicEnergy = if (rawEnergy > lastDynamicEnergy) {
                0.45f * lastDynamicEnergy + 0.55f * rawEnergy
            } else {
                0.86f * lastDynamicEnergy + 0.14f * rawEnergy
            }
            return lastDynamicEnergy
        }
    }

    private val tracks = LinkedHashMap<Int, EmitterTrack>()
    private val emptyHeatmap = FloatArray(GRID * GRID)
    private val emptyMesh = FloatArray(MESH_N * MESH_N)
    private val modalityTensor = FloatArray(4 * TENSOR_H * TENSOR_W)
    private val modalityMask = FloatArray(4)

    private var calibrationUntilMs: Long = 0L
    private var smoothConfidence: Float = 0f
    private var smoothFieldEnergy: Float = 0f
    private var wasLocked: Boolean = false
    private var zeroYawRad: Float = 0f
    private var zeroPitchRad: Float = 0f
    private var visorZeroed: Boolean = false
    private var smoothVisorYaw: Float = 0f
    private var smoothVisorPitch: Float = 0f

    fun triggerRoomSweep(nowMs: Long = System.currentTimeMillis()) {
        calibrationUntilMs = nowMs + 1500L
        visorZeroed = false
        synchronized(tracks) { tracks.values.forEach { it.resetBaseline(it.lastRawDbm) } }
        smoothConfidence = 0f
        smoothFieldEnergy = 0f
        wasLocked = false
    }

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
            if (abs(series[i] - med) > max(nSigmas * mad, 0.25f)) out[i] = med
        }
        return out
    }

    fun process(batch: SensorBatch): PhantomFrame {
        val nowMs = batch.timestampMs
        val calibrating = nowMs < calibrationUntilMs

        if (!visorZeroed) {
            zeroYawRad = batch.imu.yawRad
            zeroPitchRad = batch.imu.pitchRad
            visorZeroed = true
        }
        val relYaw = wrapAngle(batch.imu.yawRad - zeroYawRad).coerceIn(-1.15f, 1.15f)
        val relPitch = (batch.imu.pitchRad - zeroPitchRad).coerceIn(-0.55f, 0.55f)
        smoothVisorYaw += 0.18f * (relYaw - smoothVisorYaw)
        smoothVisorPitch += 0.18f * (relPitch - smoothVisorPitch)

        val motionMetric = batch.imu.linearAccelMag + 1.85f * batch.imu.gyroMag
        val motionRejection = exp(-0.72f * max(0f, motionMetric - 0.35f)).coerceIn(0.08f, 1.0f)

        var wifiCount = 0; var wifiBest = -127; var wifiFreq = 0
        var cellCount = 0; var cellBest = -127; var cellRat = "SCAN"
        var bleCount = 0; var snrAcc = 0f; var snrCount = 0
        var peakDynEnergy = 0f

        synchronized(tracks) {
            for (s in batch.emitters) {
                val track = tracks.getOrPut(s.emitterHash) {
                    EmitterTrack(s.emitterHash, s.modality, s.rssiDbm, s.qualityMetric)
                }
                val dyn = track.update(s.rssiDbm, s.qualityMetric, s.rangeMeters, nowMs, calibrating) * motionRejection
                if (dyn > peakDynEnergy) peakDynEnergy = dyn

                when (s.modality) {
                    RfModality.WIFI -> {
                        wifiCount++
                        if (s.rssiDbm > wifiBest) { wifiBest = s.rssiDbm.toInt(); wifiFreq = s.frequencyMhz }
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
                if (s.snrDb != 0f) { snrAcc += s.snrDb; snrCount++ }
            }
            val staleCutoff = nowMs - 18_000L
            tracks.entries.removeIf { it.value.lastSeenMs < staleCutoff }
        }

        val fieldEnergyInst = if (calibrating) 0f else (1f - exp(-peakDynEnergy * 1.8f)).coerceIn(0f, 1f)
        smoothFieldEnergy = 0.80f * smoothFieldEnergy + 0.20f * fieldEnergyInst
        smoothConfidence = smoothFieldEnergy

        val locked = !calibrating && smoothConfidence >= 0.42f
        val justLocked = locked && !wasLocked
        wasLocked = locked

        return PhantomFrame(
            heatmap32x32 = emptyHeatmap.copyOf(),      // Zero fake RF spatial blobs
            staticWallMap32x32 = FloatArray(GRID * GRID) { if (wifiCount + cellCount > 0) 0.30f else 0f },
            meshZ20x20 = emptyMesh.copyOf(),
            wallRelief20x20 = emptyMesh.copyOf(),
            emitters3d = emptyList(),                  // Zero fake hashed 3D router coordinates
            people3d = emptyList(),                    // Zero fake 17-joint RF skeletons
            keypoints17 = emptyList(),
            skeletonTrails = emptyList(),
            centroidNorm = Vec2(0.5f, 0.5f),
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
                detectedPeopleCount = 0,
                confidencePct = (smoothConfidence * 100f).toInt().coerceIn(0, 99),
                signalSnrDb = if (snrCount > 0) snrAcc / snrCount else smoothFieldEnergy * 16f,
                neuralPriorActive = false,
                activeModalityMask = "${if (wifiCount > 0) 1 else 0}${if (batch.wifiRttActiveCount > 0) 1 else 0}${if (cellCount > 0) 1 else 0}${if (bleCount > 0) 1 else 0}",
                isCalibrating = calibrating,
                visorYawDeg = (smoothVisorYaw * 180f / PI.toFloat()).toInt(),
                visorPitchDeg = (smoothVisorPitch * 180f / PI.toFloat()).toInt(),
                estimatedCentroidMeters = Vec2(5f, 5f),
                estimatedVelocityMps = Vec2(0f, 0f),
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
}
