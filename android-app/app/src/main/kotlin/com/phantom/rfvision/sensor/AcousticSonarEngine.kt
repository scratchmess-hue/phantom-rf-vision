package com.phantom.rfvision.sensor

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.os.Build
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

enum class SonarPowerMode(val label: String, val pcmGain: Float) {
    MAX("ULTRA:MAX", 29500f),
    PET_SAFE("ULTRA:LOW", 7500f),
    MUTE("SONAR:MUTE", 0f),
}

/** Physical ultrasonic bounce peak with per-peak AoA and Slow-Time Doppler/Respiration frequency. */
data class AcousticBouncePeak(
    val rangeMeters: Float,
    val snrDb: Float,
    val strength: Float,
    val isDynamicMti: Boolean,
    val lateralAngleRad: Float,
    val dominantFreqHz: Float = 0f, // 0 Hz = static wall, 0.18-0.35 Hz = human breath, 0.35-4.0 Hz = pet/motion
)

data class AcousticSonarSnapshot(
    val active: Boolean = false,
    val stereoMic: Boolean = false,
    val sampleRateHz: Int = 48000,
    val pulseCount: Long = 0L,
    val directPathLocked: Boolean = false,
    val powerMode: SonarPowerMode = SonarPowerMode.MAX,
    val ambientRmsDb: Float = -65f,
    val audibleMotionEnergy: Float = 0f,
    val audibleAzimuthRad: Float = 0f,
    val rangeProfile64: FloatArray = FloatArray(64),
    val mtiProfile64: FloatArray = FloatArray(64),
    val waterfallRange32x64: FloatArray = FloatArray(32 * 64),
    val waterfallMti32x64: FloatArray = FloatArray(32 * 64),
    val peaks: List<AcousticBouncePeak> = emptyList(),
    val nearestWallMeters: Float = 0f,
    val peakSnrDb: Float = 0f,
    val timestampMs: Long = System.currentTimeMillis(),
)

/**
 * PHANTOM v7.0 — Zero-Hallucination Ultrasonic Range-Doppler Sonar Engine.
 * - 18.4–22.8 kHz Blackman-Harris FMCW chirp (delta_R = 3.9 cm)
 * - 32-frame Slow-Time FFT per range bin for true Zero-Doppler clutter removal & breathing/pet frequency separation
 * - Per-peak localized stereo GCC-PHAT AoA (resolves multiple targets at different angles)
 */
class AcousticSonarEngine(private val context: Context) {

    companion object {
        const val SAMPLE_RATE = 48_000
        const val SPEED_OF_SOUND = 343.0f
        const val FFT_SIZE = 4096
        const val CHIRP_SAMPLES = 960
        const val F_START_HZ = 18_400.0
        const val F_END_HZ = 22_800.0
        const val MIN_RANGE_M = 0.35f
        const val MAX_RANGE_M = 10.0f
        const val MIC_BASELINE_M = 0.155f
        const val PROFILE_BINS = 64
        const val SLOW_TIME_N = 32       // 32 pulses @ ~8 Hz PRF (~4.0s coherent window, 0.25 Hz bin spacing)
        const val PRF_HZ = 8.0f

        const val BP_BIN_LO = ((18_000.0 / SAMPLE_RATE) * FFT_SIZE).toInt()
        const val BP_BIN_HI = ((23_200.0 / SAMPLE_RATE) * FFT_SIZE).toInt()

        fun fftInPlace(re: FloatArray, im: FloatArray, inverse: Boolean) {
            val n = re.size
            var j = 0
            for (i in 1 until n) {
                var bit = n shr 1
                while ((j and bit) != 0) {
                    j = j xor bit
                    bit = bit shr 1
                }
                j = j xor bit
                if (i < j) {
                    val tr = re[i]; re[i] = re[j]; re[j] = tr
                    val ti = im[i]; im[i] = im[j]; im[j] = ti
                }
            }
            var len = 2
            val sign = if (inverse) 1.0 else -1.0
            while (len <= n) {
                val half = len shr 1
                val angStep = sign * 2.0 * PI / len
                val wStepRe = cos(angStep).toFloat()
                val wStepIm = sin(angStep).toFloat()
                var i = 0
                while (i < n) {
                    var wRe = 1f
                    var wIm = 0f
                    for (k in 0 until half) {
                        val uIdx = i + k
                        val vIdx = uIdx + half
                        val vRe = re[vIdx] * wRe - im[vIdx] * wIm
                        val vIm = re[vIdx] * wIm + im[vIdx] * wRe
                        re[vIdx] = re[uIdx] - vRe
                        im[vIdx] = im[uIdx] - vIm
                        re[uIdx] += vRe
                        im[uIdx] += vIm
                        val nextWRe = wRe * wStepRe - wIm * wStepIm
                        wIm = wRe * wStepIm + wIm * wStepRe
                        wRe = nextWRe
                    }
                    i += len
                }
                len = len shl 1
            }
            if (inverse) {
                val invN = 1f / n
                for (i in 0 until n) {
                    re[i] *= invN
                    im[i] *= invN
                }
            }
        }
    }

    private val unitChirp = FloatArray(CHIRP_SAMPLES)
    private val txPcmMax = ShortArray(CHIRP_SAMPLES)
    private val txPcmLow = ShortArray(CHIRP_SAMPLES)
    private val refConjRe = FloatArray(FFT_SIZE)
    private val refConjIm = FloatArray(FFT_SIZE)

    // Pre-allocated zero-GC DSP buffers
    private val rxRe = FloatArray(FFT_SIZE)
    private val rxIm = FloatArray(FFT_SIZE)
    private val envBuf = FloatArray(FFT_SIZE)

    // 2D Slow-Time Circular Buffer [SLOW_TIME_N x PROFILE_BINS] for Range-Doppler FFT
    private val slowRe = Array(PROFILE_BINS) { FloatArray(SLOW_TIME_N) }
    private val slowIm = Array(PROFILE_BINS) { FloatArray(SLOW_TIME_N) }
    private val slowHann = FloatArray(SLOW_TIME_N) { i ->
        (0.5 * (1.0 - cos(2.0 * PI * i / (SLOW_TIME_N - 1)))).toFloat()
    }
    private val dopplerRe = FloatArray(SLOW_TIME_N)
    private val dopplerIm = FloatArray(SLOW_TIME_N)
    private var slowHead = 0
    private var slowFilled = 0

    private val waterfallRange = FloatArray(32 * PROFILE_BINS)
    private val waterfallMti = FloatArray(32 * PROFILE_BINS)

    @Volatile
    var powerMode: SonarPowerMode = SonarPowerMode.MAX

    @Volatile
    var latestSnapshot: AcousticSonarSnapshot = AcousticSonarSnapshot()
        private set

    private var sonarJob: Job? = null
    private var pulseCounter = 0L

    init {
        buildUltrasonicChirpTemplate()
    }

    private fun buildUltrasonicChirpTemplate() {
        val dur = CHIRP_SAMPLES.toDouble() / SAMPLE_RATE
        val kSweep = (F_END_HZ - F_START_HZ) / dur
        val tmpRe = FloatArray(FFT_SIZE)
        val tmpIm = FloatArray(FFT_SIZE)

        val a0 = 0.35875; val a1 = 0.48829; val a2 = 0.14128; val a3 = 0.01168
        var energySum = 0.0
        for (i in 0 until CHIRP_SAMPLES) {
            val t = i.toDouble() / SAMPLE_RATE
            val frac = i.toDouble() / (CHIRP_SAMPLES - 1)
            val bhWin = a0 - a1 * cos(2.0 * PI * frac) + a2 * cos(4.0 * PI * frac) - a3 * cos(6.0 * PI * frac)
            val phase = 2.0 * PI * (F_START_HZ * t + 0.5 * kSweep * t * t)
            val s = (sin(phase) * bhWin).toFloat()
            unitChirp[i] = s
            txPcmMax[i] = (s * SonarPowerMode.MAX.pcmGain).toInt().coerceIn(-32767, 32767).toShort()
            txPcmLow[i] = (s * SonarPowerMode.PET_SAFE.pcmGain).toInt().coerceIn(-32767, 32767).toShort()
            tmpRe[i] = s
            energySum += s * s
        }

        fftInPlace(tmpRe, tmpIm, inverse = false)
        val invE = (2.0 / max(energySum, 1e-6)).toFloat()
        for (i in BP_BIN_LO..BP_BIN_HI) {
            refConjRe[i] = tmpRe[i] * invE
            refConjIm[i] = -tmpIm[i] * invE
        }
    }

    fun resetStaticAcousticBaseline() {
        for (b in 0 until PROFILE_BINS) {
            slowRe[b].fill(0f)
            slowIm[b].fill(0f)
        }
        slowHead = 0
        slowFilled = 0
        waterfallRange.fill(0f)
        waterfallMti.fill(0f)
    }

    fun analyzeCapturedWindow(
        monoSamples: FloatArray,
        rightSamples: FloatArray? = null,
        activeMode: SonarPowerMode = powerMode,
    ): AcousticSonarSnapshot {
        val n = min(monoSamples.size, FFT_SIZE)
        rxRe.fill(0f)
        rxIm.fill(0f)

        var audibleSq = 0.0
        var lpf = 0f
        for (i in 0 until n) {
            val s = monoSamples[i]
            rxRe[i] = s
            lpf += 0.35f * (s - lpf)
            audibleSq += lpf * lpf
        }
        val audibleRms = sqrt(audibleSq / max(1, n)).toFloat()
        val ambientDb = (20.0 * log10(max(audibleRms.toDouble(), 1e-5))).toFloat().coerceIn(-90f, 0f)
        val audibleMotion = ((ambientDb + 58f) / 36f).coerceIn(0f, 1f)
        val passiveAzimuth = if (rightSamples != null && audibleMotion > 0.25f) {
            estimateAudibleStereoAngle(monoSamples, rightSamples)
        } else 0f

        if (activeMode == SonarPowerMode.MUTE) {
            return AcousticSonarSnapshot(
                active = true,
                stereoMic = rightSamples != null,
                pulseCount = pulseCounter,
                directPathLocked = false,
                powerMode = activeMode,
                ambientRmsDb = ambientDb,
                audibleMotionEnergy = audibleMotion,
                audibleAzimuthRad = passiveAzimuth,
                timestampMs = System.currentTimeMillis(),
            )
        }

        // 1. Bandpass-Gated Analytic Hilbert Matched Filter [18.0 .. 23.2 kHz]
        fftInPlace(rxRe, rxIm, inverse = false)
        for (i in 0 until FFT_SIZE) {
            if (i in BP_BIN_LO..BP_BIN_HI) {
                val a = rxRe[i]; val b = rxIm[i]
                val c = refConjRe[i]; val d = refConjIm[i]
                rxRe[i] = a * c - b * d
                rxIm[i] = a * d + b * c
            } else {
                rxRe[i] = 0f
                rxIm[i] = 0f
            }
        }
        fftInPlace(rxRe, rxIm, inverse = true)

        var directIdx = 0
        var directMax = 0f
        val directSearchEnd = min(FFT_SIZE / 2, 1800)
        for (i in 0 until FFT_SIZE) {
            val m = hypot(rxRe[i], rxIm[i])
            envBuf[i] = m
            if (i < directSearchEnd && m > directMax) {
                directMax = m
                directIdx = i
            }
        }

        val samplesPerMeter = (2f * SAMPLE_RATE) / SPEED_OF_SOUND
        val rStartSample = (directIdx + (MIN_RANGE_M * samplesPerMeter).toInt()).coerceIn(0, FFT_SIZE - 1)
        val rEndSample = (directIdx + (MAX_RANGE_M * samplesPerMeter).toInt()).coerceIn(rStartSample + 1, FFT_SIZE)
        val validSpan = rEndSample - rStartSample

        val floorSamples = FloatArray(min(256, max(16, validSpan)))
        val stride = max(1, validSpan / floorSamples.size)
        for (i in floorSamples.indices) {
            floorSamples[i] = envBuf[(rStartSample + i * stride).coerceIn(0, FFT_SIZE - 1)]
        }
        floorSamples.sort()
        val noiseFloor = max(floorSamples[(floorSamples.size * 0.35f).toInt()], 1e-6f)
        val directSnrDb = (20.0 * log10(max(directMax / noiseFloor, 1f).toDouble())).toFloat()
        val directLocked = directMax > 1e-4f && directSnrDb > 10.0f

        val dirRe = if (directLocked) rxRe[directIdx] / max(directMax, 1e-6f) else 1f
        val dirIm = if (directLocked) rxIm[directIdx] / max(directMax, 1e-6f) else 0f

        // 2. Range Profile + 2D Slow-Time FFT Range-Doppler Extraction
        val binSpanM = (MAX_RANGE_M - MIN_RANGE_M) / PROFILE_BINS
        val profileNorm = FloatArray(PROFILE_BINS)
        val snrDbBins = FloatArray(PROFILE_BINS)
        val mtiNorm = FloatArray(PROFILE_BINS)
        val domFreqBins = FloatArray(PROFILE_BINS)
        val peakSampleBins = IntArray(PROFILE_BINS)
        var maxPeakSnr = 0f

        if (directLocked) {
            for (b in 0 until PROFILE_BINS) {
                val r0 = MIN_RANGE_M + b * binSpanM
                val r1 = r0 + binSpanM
                val s0 = (directIdx + (r0 * samplesPerMeter).toInt()).coerceIn(0, FFT_SIZE - 1)
                val s1 = (directIdx + (r1 * samplesPerMeter).toInt()).coerceIn(s0 + 1, FFT_SIZE)

                var peakIdx = s0
                var peakMag = 0f
                for (s in s0 until s1) {
                    if (envBuf[s] > peakMag) {
                        peakMag = envBuf[s]
                        peakIdx = s
                    }
                }
                peakSampleBins[b] = peakIdx

                val rMid = 0.5f * (r0 + r1)
                val rawSnrDb = (20.0 * log10(max(peakMag / noiseFloor, 1f).toDouble())).toFloat()
                val rangeGainDb = (3.5 * log10(max(rMid.toDouble(), 1.0))).toFloat()
                val effSnrDb = max(0f, rawSnrDb + rangeGainDb - 2.5f)
                snrDbBins[b] = effSnrDb
                if (effSnrDb > maxPeakSnr) maxPeakSnr = effSnrDb
                profileNorm[b] = (effSnrDb / 26.0f).coerceIn(0f, 1f)

                // Phase-coherent de-rotated complex sample pushed into Slow-Time circular buffer
                val zRe = (rxRe[peakIdx] * dirRe + rxIm[peakIdx] * dirIm) / noiseFloor
                val zIm = (rxIm[peakIdx] * dirRe - rxRe[peakIdx] * dirIm) / noiseFloor
                slowRe[b][slowHead] = zRe
                slowIm[b][slowHead] = zIm

                // Run Slow-Time FFT once we have >= 8 frames
                if (slowFilled >= 8 && effSnrDb > 4.5f) {
                    var meanRe = 0f
                    var meanIm = 0f
                    for (m in 0 until SLOW_TIME_N) {
                        meanRe += slowRe[b][m]
                        meanIm += slowIm[b][m]
                    }
                    meanRe /= SLOW_TIME_N
                    meanIm /= SLOW_TIME_N

                    // Subtract DC (Zero-Doppler static wall clutter) + apply Hann window
                    for (m in 0 until SLOW_TIME_N) {
                        val idx = (slowHead + 1 + m) % SLOW_TIME_N
                        val w = slowHann[m]
                        dopplerRe[m] = (slowRe[b][idx] - meanRe) * w
                        dopplerIm[m] = (slowIm[b][idx] - meanIm) * w
                    }
                    fftInPlace(dopplerRe, dopplerIm, inverse = false)

                    // Find peak non-zero Doppler bin (k = 1 .. SLOW_TIME_N/2)
                    var bestK = 0
                    var bestMag = 0f
                    var sumMag = 0f
                    val halfN = SLOW_TIME_N / 2
                    for (k in 1..halfN) {
                        val mPos = hypot(dopplerRe[k], dopplerIm[k])
                        val mNeg = if (k < halfN) hypot(dopplerRe[SLOW_TIME_N - k], dopplerIm[SLOW_TIME_N - k]) else 0f
                        val mTot = max(mPos, mNeg)
                        sumMag += mTot
                        if (mTot > bestMag) {
                            bestMag = mTot
                            bestK = k
                        }
                    }
                    val avgDoppler = max(1e-5f, sumMag / halfN)
                    val dopplerSnr = bestMag / avgDoppler
                    val dopplerDb = (20.0 * log10(max(bestMag / SLOW_TIME_N, 1f).toDouble())).toFloat()

                    // True dynamic energy requires BOTH spectral prominence AND real amplitude above floor
                    mtiNorm[b] = if (dopplerSnr > 1.85f && dopplerDb > 3.5f) {
                        ((dopplerDb - 3.0f) * 0.06f + (dopplerSnr - 1.8f) * 0.14f).coerceIn(0f, 1f)
                    } else 0f
                    domFreqBins[b] = (bestK.toFloat() * PRF_HZ) / SLOW_TIME_N
                }
            }
            slowHead = (slowHead + 1) % SLOW_TIME_N
            if (slowFilled < SLOW_TIME_N) slowFilled++
        }

        // 3. OS-CFAR Peak Extraction + Per-Peak Localized Stereo AoA
        val peaks = ArrayList<AcousticBouncePeak>(8)
        var nearestWall = 0f
        if (directLocked) {
            val neighbors = FloatArray(8)
            for (b in 2 until PROFILE_BINS - 2) {
                val snr = snrDbBins[b]
                if (snr < 7.2f) continue
                if (snr < snrDbBins[b - 1] || snr < snrDbBins[b + 1]) continue

                var nCnt = 0
                for (k in (b - 5)..(b + 5)) {
                    if (k in 0 until PROFILE_BINS && abs(k - b) >= 2 && nCnt < neighbors.size) {
                        neighbors[nCnt++] = snrDbBins[k]
                    }
                }
                val localSlice = neighbors.copyOf(nCnt).also { it.sort() }
                val localMedian = if (nCnt > 0) localSlice[nCnt / 2] else 2f

                if (snr > localMedian + 5.0f) {
                    val rMeters = MIN_RANGE_M + (b + 0.5f) * binSpanM
                    val isHarmonicGhost = peaks.any { prev ->
                        val near2x = abs(rMeters - prev.rangeMeters * 2f) < 0.30f
                        val near3x = abs(rMeters - prev.rangeMeters * 3f) < 0.35f
                        (near2x || near3x) && snr < prev.snrDb + 3.0f
                    }
                    if (isHarmonicGhost) continue

                    // Per-peak localized stereo GCC-PHAT centered on this exact echo's sample index
                    val peakAoA = if (rightSamples != null) {
                        estimateLocalizedUltrasonicAngle(monoSamples, rightSamples, peakSampleBins[b])
                    } else 0f

                    val isMoving = mtiNorm[b] > 0.35f
                    peaks.add(
                        AcousticBouncePeak(
                            rangeMeters = rMeters,
                            snrDb = snr,
                            strength = (snr / 24.0f).coerceIn(0.15f, 1f),
                            isDynamicMti = isMoving,
                            lateralAngleRad = peakAoA,
                            dominantFreqHz = if (isMoving) domFreqBins[b] else 0f,
                        )
                    )
                    if (nearestWall == 0f || rMeters < nearestWall) nearestWall = rMeters
                }
            }
            peaks.sortByDescending { it.snrDb }

            System.arraycopy(waterfallRange, PROFILE_BINS, waterfallRange, 0, 31 * PROFILE_BINS)
            System.arraycopy(profileNorm, 0, waterfallRange, 31 * PROFILE_BINS, PROFILE_BINS)
            System.arraycopy(waterfallMti, PROFILE_BINS, waterfallMti, 0, 31 * PROFILE_BINS)
            System.arraycopy(mtiNorm, 0, waterfallMti, 31 * PROFILE_BINS, PROFILE_BINS)
        }

        return AcousticSonarSnapshot(
            active = true,
            stereoMic = rightSamples != null,
            pulseCount = pulseCounter,
            directPathLocked = directLocked,
            powerMode = activeMode,
            ambientRmsDb = ambientDb,
            audibleMotionEnergy = audibleMotion,
            audibleAzimuthRad = passiveAzimuth,
            rangeProfile64 = profileNorm,
            mtiProfile64 = mtiNorm,
            waterfallRange32x64 = waterfallRange.copyOf(),
            waterfallMti32x64 = waterfallMti.copyOf(),
            peaks = peaks.take(6),
            nearestWallMeters = nearestWall,
            peakSnrDb = maxPeakSnr,
            timestampMs = System.currentTimeMillis(),
        )
    }

    /** Localized 256-sample ultrasonic GCC-PHAT centered on a specific echo peak for independent per-target AoA. */
    private fun estimateLocalizedUltrasonicAngle(left: FloatArray, right: FloatArray, centerSample: Int): Float {
        val n = 256
        val maxStart = max(0, min(left.size, right.size) - n)
        val start = (centerSample - n / 2).coerceIn(0, maxStart)
        if (left.size < start + n || right.size < start + n) return 0f
        return gccPhatAngle(
            left, right, start, n,
            binLo = (18_000.0 * n / SAMPLE_RATE).toInt(),
            binHi = (23_200.0 * n / SAMPLE_RATE).toInt(),
        )
    }

    private fun estimateAudibleStereoAngle(left: FloatArray, right: FloatArray): Float {
        val n = 512
        val start = max(0, min(left.size, right.size) - n)
        if (left.size < n || right.size < n) return 0f
        return gccPhatAngle(
            left, right, start, n,
            binLo = (300.0 * n / SAMPLE_RATE).toInt(),
            binHi = (4000.0 * n / SAMPLE_RATE).toInt(),
        )
    }

    private fun gccPhatAngle(left: FloatArray, right: FloatArray, start: Int, n: Int, binLo: Int, binHi: Int): Float {
        val lRe = FloatArray(n); val lIm = FloatArray(n)
        val rRe = FloatArray(n); val rIm = FloatArray(n)
        for (i in 0 until n) {
            val w = (0.5 * (1.0 - cos(2.0 * PI * i / (n - 1)))).toFloat()
            lRe[i] = left[start + i] * w
            rRe[i] = right[start + i] * w
        }
        fftInPlace(lRe, lIm, inverse = false)
        fftInPlace(rRe, rIm, inverse = false)
        for (i in 0 until n) {
            val inBand = (i in binLo..binHi) || (i in (n - binHi)..(n - binLo))
            if (inBand) {
                val re = lRe[i] * rRe[i] + lIm[i] * rIm[i]
                val im = lIm[i] * rRe[i] - lRe[i] * rIm[i]
                val mag = max(hypot(re, im), 1e-6f)
                lRe[i] = re / mag
                lIm[i] = im / mag
            } else {
                lRe[i] = 0f
                lIm[i] = 0f
            }
        }
        fftInPlace(lRe, lIm, inverse = true)
        val maxLag = 21
        var bestLag = 0; var bestVal = -1f
        for (lag in -maxLag..maxLag) {
            val idx = (lag + n) % n
            if (lRe[idx] > bestVal) {
                bestVal = lRe[idx]
                bestLag = lag
            }
        }
        val tau = bestLag.toFloat() / SAMPLE_RATE
        return asin(((SPEED_OF_SOUND * tau) / MIC_BASELINE_M).coerceIn(-0.90f, 0.90f))
    }

    @SuppressLint("MissingPermission")
    fun start(scope: CoroutineScope) {
        stop()
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            latestSnapshot = AcousticSonarSnapshot(active = false)
            return
        }

        sonarJob = scope.launch(Dispatchers.IO) {
            var recorder: AudioRecord? = null
            var track: AudioTrack? = null
            var isStereo = false
            try {
                val sources = buildList {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) add(MediaRecorder.AudioSource.UNPROCESSED)
                    add(MediaRecorder.AudioSource.CAMCORDER)
                    add(MediaRecorder.AudioSource.MIC)
                }

                for (src in sources) {
                    for (stereoTry in listOf(true, false)) {
                        val chCfg = if (stereoTry) AudioFormat.CHANNEL_IN_STEREO else AudioFormat.CHANNEL_IN_MONO
                        val minBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE, chCfg, AudioFormat.ENCODING_PCM_16BIT)
                        if (minBuf <= 0) continue
                        val candidate = try {
                            AudioRecord(
                                src, SAMPLE_RATE, chCfg, AudioFormat.ENCODING_PCM_16BIT,
                                max(minBuf * 2, FFT_SIZE * (if (stereoTry) 4 else 2)),
                            )
                        } catch (_: Throwable) {
                            null
                        }
                        if (candidate != null && candidate.state == AudioRecord.STATE_INITIALIZED) {
                            recorder = candidate
                            isStereo = stereoTry
                            break
                        } else {
                            candidate?.release()
                        }
                    }
                    if (recorder != null) break
                }

                val rec = recorder ?: return@launch
                val trackBufBytes = max(
                    AudioTrack.getMinBufferSize(SAMPLE_RATE, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT),
                    CHIRP_SAMPLES * 4,
                )
                track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(SAMPLE_RATE)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(trackBufBytes)
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .build()

                rec.startRecording()
                track.play()

                val rawShorts = ShortArray(FFT_SIZE * (if (isStereo) 2 else 1))
                val monoFloat = FloatArray(FFT_SIZE)
                val rightFloat = if (isStereo) FloatArray(FFT_SIZE) else null

                while (isActive) {
                    val modeNow = powerMode
                    when (modeNow) {
                        SonarPowerMode.MAX -> track.write(txPcmMax, 0, txPcmMax.size)
                        SonarPowerMode.PET_SAFE -> track.write(txPcmLow, 0, txPcmLow.size)
                        SonarPowerMode.MUTE -> Unit
                    }

                    var readTotal = 0
                    val targetCount = rawShorts.size
                    while (readTotal < targetCount && isActive) {
                        val nRead = rec.read(rawShorts, readTotal, targetCount - readTotal)
                        if (nRead <= 0) break
                        readTotal += nRead
                    }

                    if (readTotal >= targetCount / 2) {
                        val inv32k = 1f / 32768f
                        if (isStereo && rightFloat != null) {
                            val pairs = min(FFT_SIZE, readTotal / 2)
                            for (i in 0 until pairs) {
                                monoFloat[i] = rawShorts[i * 2] * inv32k
                                rightFloat[i] = rawShorts[i * 2 + 1] * inv32k
                            }
                        } else {
                            val cnt = min(FFT_SIZE, readTotal)
                            for (i in 0 until cnt) monoFloat[i] = rawShorts[i] * inv32k
                        }
                        pulseCounter++
                        latestSnapshot = analyzeCapturedWindow(monoFloat, rightFloat, modeNow)
                    }
                    delay(40L)
                }
            } catch (_: Throwable) {
                latestSnapshot = AcousticSonarSnapshot(active = false)
            } finally {
                try { recorder?.stop(); recorder?.release() } catch (_: Throwable) {}
                try { track?.stop(); track?.release() } catch (_: Throwable) {}
            }
        }
    }

    fun stop() {
        sonarJob?.cancel()
        sonarJob = null
    }
}
