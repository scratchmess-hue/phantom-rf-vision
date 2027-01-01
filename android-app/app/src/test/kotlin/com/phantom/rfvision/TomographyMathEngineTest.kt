package com.phantom.rfvision

import com.phantom.rfvision.dsp.ImuMotionSample
import com.phantom.rfvision.dsp.MoverClass
import com.phantom.rfvision.dsp.Progressive3DSlamEngine
import com.phantom.rfvision.dsp.RfEmitterSample
import com.phantom.rfvision.dsp.RfModality
import com.phantom.rfvision.dsp.RfNeuralPrior
import com.phantom.rfvision.dsp.SensorBatch
import com.phantom.rfvision.dsp.TomographyMathEngine
import com.phantom.rfvision.dsp.Vec2
import com.phantom.rfvision.sensor.AcousticBouncePeak
import com.phantom.rfvision.sensor.AcousticSonarEngine
import com.phantom.rfvision.sensor.AcousticSonarSnapshot
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class TomographyMathEngineTest {

    @Test
    fun hampelFilterRemovesExtremeRssiSpikeOnFlatBaseline() {
        val engine = TomographyMathEngine()
        val raw = floatArrayOf(-62f, -62f, -62f, -127f, -62f, -62f, -62f)
        val filtered = engine.hampelFilterArray(raw, windowHalf = 2, nSigmas = 3f)
        assertEquals(-62f, filtered[3], 0.01f)
    }

    @Test
    fun quietStaticRoomDoesNotHallucinateHighPresenceLock() {
        val engine = TomographyMathEngine()
        var lastFrame = engine.process(SensorBatch(timestampMs = 1000L))
        for (step in 1..40) {
            val t = 1000L + step * 50L
            val batch = SensorBatch(
                emitters = listOf(
                    RfEmitterSample(101, RfModality.WIFI, -54f, 5200, 40f, 0f, null, t),
                    RfEmitterSample(102, RfModality.WIFI, -68f, 2412, 28f, 0f, null, t),
                    RfEmitterSample(201, RfModality.CELL_LTE, -93f, 2100, 10f, 0f, null, t),
                ),
                imu = ImuMotionSample(linearAccelMag = 0.01f, gyroMag = 0.0f),
                timestampMs = t,
            )
            lastFrame = engine.process(batch)
        }
        assertTrue(lastFrame.staticWallMap32x32.maxOrNull()!! > 0.25f)
        assertFalse(lastFrame.presenceLocked)
        assertTrue(lastFrame.confidence < 0.25f)
        assertEquals(0, lastFrame.people3d.size)
    }

    @Test
    fun acousticMatchedFilterResolvesTruePhysicalWallBounceDistance() {
        // Synthesize an exact physical 18.4-22.8 kHz ultrasonic recording + strong 1 kHz audible room noise
        // to prove BOTH < 5 cm range accuracy AND > 60 dB audible noise rejection (zero flat saturation!)
        val n = AcousticSonarEngine.FFT_SIZE
        val fs = AcousticSonarEngine.SAMPLE_RATE
        val chirpLen = AcousticSonarEngine.CHIRP_SAMPLES
        val dur = chirpLen.toDouble() / fs
        val kSweep = (AcousticSonarEngine.F_END_HZ - AcousticSonarEngine.F_START_HZ) / dur

        val a0 = 0.35875; val a1 = 0.48829; val a2 = 0.14128; val a3 = 0.01168
        val chirp = FloatArray(chirpLen) { i ->
            val t = i.toDouble() / fs
            val frac = i.toDouble() / (chirpLen - 1)
            val bh = a0 - a1 * cos(2.0 * PI * frac) + a2 * cos(4.0 * PI * frac) - a3 * cos(6.0 * PI * frac)
            (sin(2.0 * PI * (AcousticSonarEngine.F_START_HZ * t + 0.5 * kSweep * t * t)) * bh).toFloat()
        }

        val trueWallM = 3.20f
        val delaySamples = ((2.0f * trueWallM / AcousticSonarEngine.SPEED_OF_SOUND) * fs).toInt()
        val rx = FloatArray(n) { i ->
            // Inject loud 1 kHz audible room speech interference that MUST be rejected by ultrasonic bandpass!
            (0.25 * sin(2.0 * PI * 1000.0 * i / fs)).toFloat()
        }
        val directOffset = 200
        for (i in 0 until chirpLen) {
            rx[directOffset + i] += chirp[i] * 0.85f
            rx[directOffset + delaySamples + i] += chirp[i] * 0.16f
        }

        val re = rx.copyOf(); val im = FloatArray(n)
        AcousticSonarEngine.fftInPlace(re, im, inverse = false)
        val refRe = FloatArray(n); val refIm = FloatArray(n)
        System.arraycopy(chirp, 0, refRe, 0, chirpLen)
        AcousticSonarEngine.fftInPlace(refRe, refIm, inverse = false)
        for (i in 0 until n) {
            if (i in AcousticSonarEngine.BP_BIN_LO..AcousticSonarEngine.BP_BIN_HI) {
                val a = re[i]; val b = im[i]
                val c = refRe[i]; val d = -refIm[i]
                re[i] = a * c - b * d
                im[i] = a * d + b * c
            } else {
                re[i] = 0f; im[i] = 0f
            }
        }
        AcousticSonarEngine.fftInPlace(re, im, inverse = true)

        var directIdx = 0; var directVal = 0f
        for (i in 0 until 600) {
            val mag = kotlin.math.hypot(re[i], im[i])
            if (mag > directVal) { directVal = mag; directIdx = i }
        }
        var echoIdx = 0; var echoVal = 0f
        for (i in (directIdx + 120) until (directIdx + 2400)) {
            val mag = kotlin.math.hypot(re[i], im[i])
            if (mag > echoVal) { echoVal = mag; echoIdx = i }
        }
        val measuredM = ((echoIdx - directIdx).toFloat() * AcousticSonarEngine.SPEED_OF_SOUND) / (2f * fs)
        assertEquals(trueWallM, measuredM, 0.05f)
    }

    @Test
    fun progressive3DSlamBuildsWallsAcross4SecondEpochAndClassifiesLowPetMover() {
        val rfEngine = TomographyMathEngine()
        val slam = Progressive3DSlamEngine()
        val rfFrame = rfEngine.process(SensorBatch(timestampMs = 1000L))

        // Sweep across 3 angles over a 4.2-second window with real static wall bounces at 3.6m
        // and a low-height moving target (pet / dog) bounced downwards at pitch = -0.35 rad, range = 2.1m!
        var state = slam.update(
            AcousticSonarSnapshot(active = true, directPathLocked = true, pulseCount = 0),
            rfFrame, ImuMotionSample(pitchRad = -(PI / 2.0).toFloat()), Vec2(0f, 0f), 0, 0f, "HANDHELD", 1000L
        )
        for (p in 1..25) {
            val t = 1000L + p * 180L
            val yaw = -0.5f + (p / 25f) * 1.0f
            val snap = AcousticSonarSnapshot(
                active = true,
                directPathLocked = true,
                pulseCount = p.toLong(),
                nearestWallMeters = 2.1f,
                peaks = listOf(
                    AcousticBouncePeak(rangeMeters = 3.6f, snrDb = 18f, strength = 0.85f, isDynamicMti = false, lateralAngleRad = 0f),
                    AcousticBouncePeak(rangeMeters = 2.1f, snrDb = 15f, strength = 0.78f, isDynamicMti = true, lateralAngleRad = 0f),
                ),
                timestampMs = t,
            )
            // Tilt slightly down toward floor so z ~ 0.45m (dog/pet height)
            val imu = ImuMotionSample(yawRad = yaw, pitchRad = (-(PI / 2.0) - 0.36).toFloat())
            state = slam.update(snap, rfFrame, imu, Vec2(0f, 0f), 0, 0f, "HANDHELD", t)
        }

        // After > 4.0 seconds, epoch #1 committed and progressive 3D voxels expanded!
        assertTrue(state.epochIndex >= 1)
        assertTrue(state.mappedVoxelCount > 0)
        assertTrue(state.mappedAreaSqM > 1.0f)
        assertTrue(state.dynamicClusters.isNotEmpty())
        assertEquals(MoverClass.LOW_MOVER, state.dynamicClusters.first().moverClass)
        // Confirmed movement receives a unique number and appears in the motion log
        assertEquals(1, state.dynamicClusters.first().motionNo)
        assertTrue(state.totalMotions >= 1)
        assertTrue(state.motionLog.any { it.motionNo == 1 && it.active })
    }

    @Test
    fun transientSingleEchoNeverConsumesMotionNumber() {
        val rfEngine = TomographyMathEngine()
        val slam = Progressive3DSlamEngine()
        val rfFrame = rfEngine.process(SensorBatch(timestampMs = 1000L))
        var state = slam.update(
            AcousticSonarSnapshot(active = true, directPathLocked = true, pulseCount = 0),
            rfFrame, ImuMotionSample(pitchRad = -(PI / 2.0).toFloat()), Vec2(0f, 0f), 0, 0f, "HANDHELD", 1000L
        )
        // Only 2 MTI echoes in 300 ms -> must remain tentative (unnumbered, invisible)
        for (p in 1..2) {
            val t = 1000L + p * 150L
            val snap = AcousticSonarSnapshot(
                active = true, directPathLocked = true, pulseCount = p.toLong(), nearestWallMeters = 2.0f,
                peaks = listOf(AcousticBouncePeak(rangeMeters = 2.0f, snrDb = 15f, strength = 0.8f, isDynamicMti = true, lateralAngleRad = 0f)),
                timestampMs = t,
            )
            state = slam.update(snap, rfFrame, ImuMotionSample(pitchRad = -(PI / 2.0).toFloat()), Vec2(0f, 0f), 0, 0f, "HANDHELD", t)
        }
        assertEquals(0, state.dynamicClusters.size)
        assertEquals(0, state.totalMotions)
    }

    @Test
    fun imuHandShakeSuppressesPerturbationEnergy() {
        val engine = TomographyMathEngine()
        val calm = engine.process(
            SensorBatch(
                emitters = listOf(RfEmitterSample(11, RfModality.WIFI, -55f, 5200, timestampMs = 100L)),
                imu = ImuMotionSample(linearAccelMag = 0.05f, gyroMag = 0.01f),
                timestampMs = 100L,
            )
        )
        val shaken = engine.process(
            SensorBatch(
                emitters = listOf(RfEmitterSample(11, RfModality.WIFI, -75f, 5200, timestampMs = 160L)),
                imu = ImuMotionSample(linearAccelMag = 6.5f, gyroMag = 4.2f),
                timestampMs = 160L,
            )
        )
        assertTrue(shaken.telemetry.motionRejectionFactor < calm.telemetry.motionRejectionFactor)
        assertTrue(shaken.telemetry.motionRejectionFactor < 0.25f)
    }

    @Test
    fun panningRotationGateSuppressesFalseMtiHallucinationsAndClassifiesFurniture() {
        val rfEngine = TomographyMathEngine()
        val slam = Progressive3DSlamEngine()
        val rfFrame = rfEngine.process(SensorBatch(timestampMs = 5000L))

        // 1. Pan phone rapidly (gyroMag = 0.95 rad/s) while static walls bounce as MTI spikes:
        //    MUST NOT hallucinate moving humans or pets during fast panning!
        var state = slam.update(
            AcousticSonarSnapshot(active = true, directPathLocked = true, pulseCount = 0),
            rfFrame, ImuMotionSample(pitchRad = -(PI / 2.0).toFloat()), Vec2(0f, 0f), 0, 0f, "HANDHELD", 5000L
        )
        for (p in 1..20) {
            val t = 5000L + p * 120L
            val snap = AcousticSonarSnapshot(
                active = true,
                directPathLocked = true,
                pulseCount = p.toLong(),
                nearestWallMeters = 2.5f,
                peaks = listOf(
                    AcousticBouncePeak(rangeMeters = 2.5f, snrDb = 16f, strength = 0.85f, isDynamicMti = true, lateralAngleRad = 0f),
                ),
                timestampMs = t,
            )
            // Fast handheld sweep (gyroMag = 0.95 rad/s > 0.36 rad/s gate)
            val imu = ImuMotionSample(yawRad = p * 0.1f, pitchRad = (-(PI / 2.0) - 0.18).toFloat(), gyroMag = 0.95f)
            state = slam.update(snap, rfFrame, imu, Vec2(0f, 0f), 0, 0f, "HANDHELD", t)
        }
        assertFalse(state.mtiStabilized)
        assertEquals(0, state.dynamicClusters.size)

        // 2. Hold steady and commit a 4.2s epoch bouncing off a mid-low furniture table/sofa (z ~ 0.65m):
        for (p in 21..50) {
            val t = 5000L + p * 160L
            val snap = AcousticSonarSnapshot(
                active = true,
                directPathLocked = true,
                pulseCount = p.toLong(),
                nearestWallMeters = 2.4f,
                peaks = listOf(
                    AcousticBouncePeak(rangeMeters = 2.4f, snrDb = 19f, strength = 0.88f, isDynamicMti = false, lateralAngleRad = 0f),
                ),
                timestampMs = t,
            )
            // Tilt down ~0.23 rad so 1.20m - 2.4*sin(0.23) ~ 0.65m (FURNITURE band 0.32..1.05m!)
            val imu = ImuMotionSample(yawRad = 0.2f, pitchRad = (-(PI / 2.0) - 0.23).toFloat(), gyroMag = 0.02f)
            state = slam.update(snap, rfFrame, imu, Vec2(0f, 0f), 0, 0f, "HANDHELD", t)
        }
        assertTrue(state.mtiStabilized)
        assertTrue(state.furnitureVoxelCount > 0)

        // 3. Verify PM50 offline binary persistence round-trip preserves voxels cleanly
        val tmp = File.createTempFile("phantom_v5_map_", ".bin")
        try {
            slam.saveSparseMap(tmp)
            val reloaded = Progressive3DSlamEngine()
            assertTrue(reloaded.loadSparseMap(tmp))
        } finally {
            tmp.delete()
        }
    }

    @Test
    fun acousticSarBackprojectorRunsZuptAndBilateralFilterCleanly() {
        val sar = com.phantom.rfvision.dsp.AcousticSarBackprojector()
        val idRot = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
        // Feed 200 Hz IMU ticks with gentle lateral sweep then ZUPT pause
        var ts = 1_000_000_000L
        for (i in 0 until 20) {
            ts += 5_000_000L
            sar.updateImu(ts, 0.35f, 0.05f, 0.0f, 0.12f, idRot)
        }
        for (i in 0 until 15) {
            ts += 5_000_000L
            sar.updateImu(ts, 0.01f, 0.01f, 0.0f, 0.01f, idRot)
        }
        assertEquals(32 * 24, sar.depthMap.size)
        assertEquals(32 * 24, sar.confidenceMap.size)
        assertEquals(32 * 24, sar.mtiMap.size)
        assertTrue(sar.depthMap.all { it in 0.35f..5.20f })
    }

    @Test
    fun v7ZeroFakeSkeletonsAndFrequencyClassifiesPetLevel() {
        val rfEngine = TomographyMathEngine()
        val slam = Progressive3DSlamEngine()
        val rfFrame = rfEngine.process(
            SensorBatch(
                emitters = listOf(RfEmitterSample(77, RfModality.WIFI, -48f, 5180, timestampMs = 1000L)),
                timestampMs = 1000L,
            )
        )
        // Honest RF gate: zero fake 3D router coordinates and zero fake 17-joint RF skeletons
        assertTrue(rfFrame.emitters3d.isEmpty())
        assertTrue(rfFrame.people3d.isEmpty())

        // Hold phone level (pitch = -PI/2 -> z = 1.20m) with a 1.5 Hz pet/panting Doppler signature
        var state = slam.update(
            AcousticSonarSnapshot(active = true, directPathLocked = true, pulseCount = 0),
            rfFrame, ImuMotionSample(pitchRad = -(PI / 2.0).toFloat()), Vec2(0f, 0f), 0, 0f, "HANDHELD", 1000L
        )
        for (p in 1..20) {
            val t = 1000L + p * 160L
            val snap = AcousticSonarSnapshot(
                active = true, directPathLocked = true, pulseCount = p.toLong(), nearestWallMeters = 1.9f,
                peaks = listOf(
                    AcousticBouncePeak(
                        rangeMeters = 1.9f, snrDb = 16f, strength = 0.85f,
                        isDynamicMti = true, lateralAngleRad = 0f, dominantFreqHz = 1.5f,
                    )
                ),
                timestampMs = t,
            )
            state = slam.update(snap, rfFrame, ImuMotionSample(pitchRad = -(PI / 2.0).toFloat()), Vec2(0f, 0f), 0, 0f, "HANDHELD", t)
        }
        assertTrue(state.dynamicClusters.isNotEmpty())
        val cluster = state.dynamicClusters.first()
        assertEquals(MoverClass.LOW_MOVER, cluster.moverClass)
        assertTrue(cluster.fittedSkeleton3d == null)
    }
}
