package com.phantom.rfvision.dsp

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Freehand Acoustic Synthetic Aperture Radar (SAR) Coherent Back-Projector (PHANTOM v6.0.0).
 *
 * Combines a 16-frame sliding window of 2x2 MIMO complex echoes + 200 Hz IMU pose
 * to synthesize a ~30 cm virtual phased array during gentle hand sweeps, outputting a
 * camera-like 32x24 metric depth, confidence, and MTI motion map with zero GC allocations.
 */
class AcousticSarBackprojector(
    val width: Int = 32,
    val height: Int = 24,
    val depthSlices: Int = 48,
    val minRangeM: Float = 0.35f,
    val maxRangeM: Float = 5.20f,
    hfovDeg: Float = 72f,
    vfovDeg: Float = 54f,
) {
    companion object {
        private const val WINDOW_FRAMES = 16
        private const val SPEED_OF_SOUND = MimoUltrasonicEngine.SPEED_OF_SOUND

        // Approximate physical speaker/mic offsets in phone body frame (meters, portrait):
        // Tx0 (Top earpiece), Tx1 (Bottom speaker), Rx0 (Top mic), Rx1 (Bottom mic)
        private val TX_BODY_Y = floatArrayOf(+0.072f, -0.072f)
        private val RX_BODY_Y = floatArrayOf(+0.070f, -0.070f)
        private val RX_BODY_X = floatArrayOf(-0.012f, +0.012f)
    }

    private class SarFrame {
        var valid = false
        val pos = FloatArray(3)
        val rot = FloatArray(9)
        val txPos = Array(2) { FloatArray(3) }
        val rxPos = Array(2) { FloatArray(3) }
        val re = Array(4) { FloatArray(MimoUltrasonicEngine.RANGE_BINS) }
        val im = Array(4) { FloatArray(MimoUltrasonicEngine.RANGE_BINS) }
    }

    private val ring = Array(WINDOW_FRAMES) { SarFrame() }
    private var head = 0
    @Volatile var frameCount: Int = 0
        private set
    @Volatile var lastDspMs: Float = 0f
        private set
    @Volatile var syntheticApertureCm: Float = 14.4f
        private set

    // Short-horizon IMU dead-reckoning state (high-pass damped to prevent drift)
    private val imuLock = Any()
    private val curPos = FloatArray(3)
    private val curVel = FloatArray(3)
    private val curRot = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
    private val snapPos = FloatArray(3)
    private val snapRot = floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f)
    private var lastImuNs = 0L

    // Precomputed unit camera-frustum ray directions (phone body frame, -Z forward)
    private val rayX = FloatArray(width * height)
    private val rayY = FloatArray(width * height)
    private val rayZ = FloatArray(width * height)
    private val depthLut = FloatArray(depthSlices)

    // Outputs: metric depth (m), confidence [0..1], and MTI motion energy [0..1]
    val depthMap = FloatArray(width * height) { maxRangeM }
    val confidenceMap = FloatArray(width * height)
    val mtiMap = FloatArray(width * height)
    private val rawDepth = FloatArray(width * height)
    private val tempDepth = FloatArray(width * height)

    // Pre-allocated MTI scratch buffers (zero heap allocations in hot loop)
    private val mtiRange = FloatArray(MimoUltrasonicEngine.RANGE_BINS)
    private val prevCh0Re = FloatArray(MimoUltrasonicEngine.RANGE_BINS)
    private val prevCh0Im = FloatArray(MimoUltrasonicEngine.RANGE_BINS)

    init {
        val tanHalfH = tan(hfovDeg * 0.5 * PI / 180.0).toFloat()
        val tanHalfV = tan(vfovDeg * 0.5 * PI / 180.0).toFloat()
        for (v in 0 until height) {
            val ny = 1f - 2f * (v + 0.5f) / height
            for (u in 0 until width) {
                val nx = 2f * (u + 0.5f) / width - 1f
                val dx = nx * tanHalfH
                val dy = ny * tanHalfV
                val dz = -1f
                val invLen = 1f / sqrt(dx * dx + dy * dy + dz * dz)
                val idx = v * width + u
                rayX[idx] = dx * invLen
                rayY[idx] = dy * invLen
                rayZ[idx] = dz * invLen
            }
        }
        val step = (maxRangeM - minRangeM) / (depthSlices - 1)
        for (s in 0 until depthSlices) {
            depthLut[s] = minRangeM + s * step
        }
    }

    fun reset() {
        synchronized(imuLock) {
            curPos.fill(0f)
            curVel.fill(0f)
            lastImuNs = 0L
        }
        head = 0
        frameCount = 0
        for (sf in ring) sf.valid = false
        depthMap.fill(maxRangeM)
        confidenceMap.fill(0f)
        mtiMap.fill(0f)
        prevCh0Re.fill(0f)
        prevCh0Im.fill(0f)
        syntheticApertureCm = 14.4f
    }

    /**
     * Feed at 200 Hz from Android SensorEventListener (TYPE_LINEAR_ACCELERATION + TYPE_ROTATION_VECTOR).
     */
    fun updateImu(
        timestampNs: Long,
        linAccBodyX: Float,
        linAccBodyY: Float,
        linAccBodyZ: Float,
        gyroNormRadS: Float,
        rotMatrix3x3: FloatArray,
    ) {
        synchronized(imuLock) {
            System.arraycopy(rotMatrix3x3, 0, curRot, 0, 9)
            if (lastImuNs == 0L) {
                lastImuNs = timestampNs
                return
            }
            val dt = ((timestampNs - lastImuNs) * 1e-9f).coerceIn(0.001f, 0.05f)
            lastImuNs = timestampNs

            // Rotate body linear acceleration into world frame
            val ax = curRot[0] * linAccBodyX + curRot[1] * linAccBodyY + curRot[2] * linAccBodyZ
            val ay = curRot[3] * linAccBodyX + curRot[4] * linAccBodyY + curRot[5] * linAccBodyZ
            val az = curRot[6] * linAccBodyX + curRot[7] * linAccBodyY + curRot[8] * linAccBodyZ
            val accNorm = sqrt(ax * ax + ay * ay + az * az)

            // Zero-Velocity Update (ZUPT) + exponential leak keeps SAR local trajectory drift-free
            if (accNorm < 0.12f && gyroNormRadS < 0.08f) {
                curVel[0] *= 0.65f; curVel[1] *= 0.65f; curVel[2] *= 0.65f
            } else {
                val leak = exp(-dt / 0.35f)
                curVel[0] = (curVel[0] + ax * dt) * leak
                curVel[1] = (curVel[1] + ay * dt) * leak
                curVel[2] = (curVel[2] + az * dt) * leak
            }
            curPos[0] += curVel[0] * dt
            curPos[1] += curVel[1] * dt
            curPos[2] += curVel[2] * dt
        }
    }

    /**
     * Push a new 2x2 MIMO acoustic frame and solve the 32x24 SAR depth image (zero heap allocations).
     */
    fun pushAndReconstruct(
        engine: MimoUltrasonicEngine,
        isPanGated: Boolean,
    ) {
        val t0 = System.nanoTime()
        synchronized(imuLock) {
            System.arraycopy(curPos, 0, snapPos, 0, 3)
            System.arraycopy(curRot, 0, snapRot, 0, 9)
        }

        val f = ring[head]
        f.valid = true
        System.arraycopy(snapPos, 0, f.pos, 0, 3)
        System.arraycopy(snapRot, 0, f.rot, 0, 9)

        for (i in 0 until 2) {
            bodyToWorld(snapPos, snapRot, 0f, TX_BODY_Y[i], 0f, f.txPos[i])
            bodyToWorld(snapPos, snapRot, RX_BODY_X[i], RX_BODY_Y[i], 0f, f.rxPos[i])
        }
        for (c in 0 until 4) {
            System.arraycopy(engine.mimoRe[c], 0, f.re[c], 0, MimoUltrasonicEngine.RANGE_BINS)
            System.arraycopy(engine.mimoIm[c], 0, f.im[c], 0, MimoUltrasonicEngine.RANGE_BINS)
        }

        // Compute stationary MTI motion energy per range bin (pre-allocated buffer)
        mtiRange.fill(0f)
        if (!isPanGated) {
            val curRe = engine.mimoRe[0]
            val curIm = engine.mimoIm[0]
            for (r in MimoUltrasonicEngine.DIRECT_BLEED_BINS until MimoUltrasonicEngine.RANGE_BINS) {
                val dRe = curRe[r] - prevCh0Re[r]
                val dIm = curIm[r] - prevCh0Im[r]
                mtiRange[r] = hypot(dRe, dIm)
            }
        }
        System.arraycopy(engine.mimoRe[0], 0, prevCh0Re, 0, MimoUltrasonicEngine.RANGE_BINS)
        System.arraycopy(engine.mimoIm[0], 0, prevCh0Im, 0, MimoUltrasonicEngine.RANGE_BINS)

        head = (head + 1) % WINDOW_FRAMES
        frameCount = min(frameCount + 1, WINDOW_FRAMES)

        // Measure current synthetic aperture span across active ring frames
        var minX = snapPos[0]; var maxX = snapPos[0]
        var minY = snapPos[1]; var maxY = snapPos[1]
        for (m in 0 until frameCount) {
            val sf = ring[m]
            if (!sf.valid) continue
            if (sf.pos[0] < minX) minX = sf.pos[0]
            if (sf.pos[0] > maxX) maxX = sf.pos[0]
            if (sf.pos[1] < minY) minY = sf.pos[1]
            if (sf.pos[1] > maxY) maxY = sf.pos[1]
        }
        syntheticApertureCm = max(14.4f, (14.4f + hypot(maxX - minX, maxY - minY) * 100f))

        val fs = engine.sampleRateHz.toFloat()
        val twoPiFc = (2.0 * PI * engine.centerFreqHz).toFloat()
        val invC = 1f / SPEED_OF_SOUND
        val maxBin = MimoUltrasonicEngine.RANGE_BINS - 2

        // Coherent SAR Back-Projection across every frustum ray (u, v)
        for (idx in 0 until width * height) {
            val rx = snapRot[0] * rayX[idx] + snapRot[1] * rayY[idx] + snapRot[2] * rayZ[idx]
            val ry = snapRot[3] * rayX[idx] + snapRot[4] * rayY[idx] + snapRot[5] * rayZ[idx]
            val rz = snapRot[6] * rayX[idx] + snapRot[7] * rayY[idx] + snapRot[8] * rayZ[idx]

            var bestDepth = maxRangeM
            var bestScore = 0f
            var meanScore = 0f
            var bestMti = 0f

            for (s in 0 until depthSlices) {
                val d = depthLut[s]
                val wx = snapPos[0] + rx * d
                val wy = snapPos[1] + ry * d
                val wz = snapPos[2] + rz * d

                var sumRe = 0f
                var sumIm = 0f

                for (m in 0 until frameCount) {
                    val sf = ring[m]
                    if (!sf.valid) continue

                    val dTx0 = dist3(wx, wy, wz, sf.txPos[0])
                    val dTx1 = dist3(wx, wy, wz, sf.txPos[1])
                    val dRx0 = dist3(wx, wy, wz, sf.rxPos[0])
                    val dRx1 = dist3(wx, wy, wz, sf.rxPos[1])

                    // 4 virtual MIMO paths: 0=(Tx0,Rx0), 1=(Tx1,Rx0), 2=(Tx0,Rx1), 3=(Tx1,Rx1)
                    for (c in 0 until 4) {
                        val pathM = when (c) {
                            0 -> dTx0 + dRx0
                            1 -> dTx1 + dRx0
                            2 -> dTx0 + dRx1
                            else -> dTx1 + dRx1
                        }
                        val tau = pathM * invC
                        val binF = tau * fs
                        val bin0 = binF.toInt()
                        if (bin0 < MimoUltrasonicEngine.DIRECT_BLEED_BINS || bin0 >= maxBin) continue

                        val frac = binF - bin0
                        val eRe = sf.re[c][bin0] + frac * (sf.re[c][bin0 + 1] - sf.re[c][bin0])
                        val eIm = sf.im[c][bin0] + frac * (sf.im[c][bin0 + 1] - sf.im[c][bin0])

                        val phase = twoPiFc * tau
                        val cp = cos(phase)
                        val sp = sin(phase)
                        sumRe += eRe * cp - eIm * sp
                        sumIm += eRe * sp + eIm * cp
                    }
                }

                val mag = hypot(sumRe, sumIm)
                meanScore += mag
                if (mag > bestScore) {
                    bestScore = mag
                    bestDepth = d
                    val mtiBin = (2f * d * invC * fs).toInt().coerceIn(0, maxBin)
                    bestMti = mtiRange[mtiBin]
                }
            }

            val avg = max(1e-6f, meanScore / depthSlices)
            val snr = ((bestScore / avg) - 1.35f).coerceIn(0f, 4f) / 4f
            rawDepth[idx] = bestDepth

            val blend = if (snr > 0.25f) 0.35f else 0.08f
            depthMap[idx] += blend * (rawDepth[idx] - depthMap[idx])
            confidenceMap[idx] = confidenceMap[idx] * 0.7f + snr * 0.3f
            mtiMap[idx] = mtiMap[idx] * 0.65f + (bestMti * 18f).coerceIn(0f, 1f) * 0.35f
        }

        applyEdgePreservingBilateralFilter()
        lastDspMs = (System.nanoTime() - t0) * 1e-6f
    }

    /**
     * Fast 3x3 bilateral filter smooths acoustic speckle on flat walls while keeping
     * doorway, furniture, and human silhouette depth discontinuities sharp.
     */
    private fun applyEdgePreservingBilateralFilter() {
        System.arraycopy(depthMap, 0, tempDepth, 0, depthMap.size)
        val invSigmaRange2 = 1f / (2f * 0.22f * 0.22f) // 22 cm depth edge threshold
        for (y in 1 until height - 1) {
            for (x in 1 until width - 1) {
                val cIdx = y * width + x
                val centerD = tempDepth[cIdx]
                var wSum = 0f
                var dSum = 0f
                for (dy in -1..1) {
                    for (dx in -1..1) {
                        val nIdx = (y + dy) * width + (x + dx)
                        val diff = tempDepth[nIdx] - centerD
                        val wSpatial = if (dx == 0 && dy == 0) 1.0f else if (dx == 0 || dy == 0) 0.6f else 0.35f
                        val wRange = exp(-(diff * diff) * invSigmaRange2)
                        val wConf = 0.15f + confidenceMap[nIdx]
                        val w = wSpatial * wRange * wConf
                        wSum += w
                        dSum += tempDepth[nIdx] * w
                    }
                }
                depthMap[cIdx] = dSum / max(1e-6f, wSum)
            }
        }
    }

    private fun bodyToWorld(
        p: FloatArray,
        r: FloatArray,
        bx: Float,
        by: Float,
        bz: Float,
        out: FloatArray,
    ) {
        out[0] = p[0] + r[0] * bx + r[1] * by + r[2] * bz
        out[1] = p[1] + r[3] * bx + r[4] * by + r[5] * bz
        out[2] = p[2] + r[6] * bx + r[7] * by + r[8] * bz
    }

    private fun dist3(x: Float, y: Float, z: Float, q: FloatArray): Float {
        val dx = x - q[0]
        val dy = y - q[1]
        val dz = z - q[2]
        return sqrt(dx * dx + dy * dy + dz * dz)
    }
}
