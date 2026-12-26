package com.phantom.rfvision.dsp

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin

/**
 * 2x2 Stereo Acoustic MIMO + Iterative CLEAN Deconvolution Engine (PHANTOM v6.0.0).
 *
 * - Left speaker (Top/Earpiece): Linear Up-Chirp 18.0 -> 23.4 kHz (B = 5.4 kHz, ~3.17 cm resolution)
 * - Right speaker (Bottom):      Linear Down-Chirp 23.4 -> 18.0 kHz (orthogonal time-reversed)
 * - Stereo mics capture 4 virtual TX-RX channels simultaneously (opportunistic 96 kHz, 48 kHz stock safe).
 * - Uses UNPROCESSED audio source when supported, falling back to VOICE_RECOGNITION (never DEFAULT/MIC).
 * - Zero heap allocations inside [processFrame].
 */
class MimoUltrasonicEngine(private val context: Context) {

    companion object {
        const val SPEED_OF_SOUND = 343.0f      // m/s @ 20C
        const val FFT_SIZE = 4096
        const val CHIRP_SAMPLES = 1152         // 24 ms @ 48 kHz
        const val RANGE_BINS = 192             // ~6.8 m max range @ 48 kHz
        const val CLEAN_MAX_ITERS = 12
        const val CLEAN_LOOP_GAIN = 0.35f
        const val CLEAN_MIN_SNR_LINEAR = 3.0f  // ~9.5 dB
        const val DIRECT_BLEED_BINS = 12       // ~0.21 m speaker-to-mic self-coupling mask
    }

    @Volatile var sampleRateHz: Int = 48000
        private set
    @Volatile var fStartHz: Float = 18000f
        private set
    @Volatile var fEndHz: Float = 23400f
        private set
    @Volatile var isRunning: Boolean = false
        private set
    @Volatile var usedUnprocessedSource: Boolean = false
        private set
    @Volatile var txGain: Float = 0.85f

    val centerFreqHz: Float
        get() = 0.5f * (fStartHz + fEndHz)

    val metersPerBin: Float
        get() = SPEED_OF_SOUND / (2f * sampleRateHz)

    // Pre-allocated zero-GC buffers
    private val upRefRe = FloatArray(FFT_SIZE)
    private val upRefIm = FloatArray(FFT_SIZE)
    private val downRefRe = FloatArray(FFT_SIZE)
    private val downRefIm = FloatArray(FFT_SIZE)
    private val psfEnv = FloatArray(65) // Centered at index 32
    private val txStereoPcm = FloatArray(FFT_SIZE * 2)
    private val txScaledPcm = FloatArray(FFT_SIZE * 2)
    private val rxStereoPcm = FloatArray(FFT_SIZE * 2)
    private val workRe = FloatArray(FFT_SIZE)
    private val workIm = FloatArray(FFT_SIZE)
    private val mic0FftRe = FloatArray(FFT_SIZE)
    private val mic0FftIm = FloatArray(FFT_SIZE)
    private val mic1FftRe = FloatArray(FFT_SIZE)
    private val mic1FftIm = FloatArray(FFT_SIZE)

    // 4 MIMO complex impulse responses: [0]=LL, [1]=LR, [2]=RL, [3]=RR
    val mimoRe = Array(4) { FloatArray(RANGE_BINS) }
    val mimoIm = Array(4) { FloatArray(RANGE_BINS) }

    // Background direct-path calibration profile (self-interference subtraction)
    private val bleedRe = Array(4) { FloatArray(RANGE_BINS) }
    private val bleedIm = Array(4) { FloatArray(RANGE_BINS) }
    private var calibrationFrames = 0

    // CLEAN deconvolved sparse/sharp scatterer map per MIMO channel
    val cleanAmp = Array(4) { FloatArray(RANGE_BINS) }
    private val residualRe = FloatArray(RANGE_BINS)
    private val residualIm = FloatArray(RANGE_BINS)

    // Reusable trig LUT for fast radix-2 FFT
    private val cosLut = FloatArray(FFT_SIZE / 2)
    private val sinLut = FloatArray(FFT_SIZE / 2)

    private var audioTrack: AudioTrack? = null
    private var audioRecord: AudioRecord? = null

    init {
        for (i in 0 until FFT_SIZE / 2) {
            val angle = -2.0 * PI * i / FFT_SIZE
            cosLut[i] = cos(angle).toFloat()
            sinLut[i] = sin(angle).toFloat()
        }
        configureWaveforms(48000, 18000f, 23400f)
    }

    internal fun configureWaveforms(fs: Int, f0: Float, f1: Float) {
        sampleRateHz = fs
        fStartHz = f0
        fEndHz = f1
        val duration = CHIRP_SAMPLES.toFloat() / fs
        val k = (f1 - f0) / duration

        txStereoPcm.fill(0f)
        upRefRe.fill(0f); upRefIm.fill(0f)
        downRefRe.fill(0f); downRefIm.fill(0f)

        var energy = 0f
        for (n in 0 until CHIRP_SAMPLES) {
            val t = n.toFloat() / fs
            // 4-term Blackman-Harris window (-92 dB sidelobe suppression, zero audible clicks)
            val a = 2.0 * PI * n / (CHIRP_SAMPLES - 1)
            val win = (0.35875 - 0.48829 * cos(a) + 0.14128 * cos(2 * a) - 0.01168 * cos(3 * a)).toFloat()
            val phiUp = 2.0 * PI * (f0 * t + 0.5 * k * t * t)
            val phiDown = 2.0 * PI * (f1 * t - 0.5 * k * t * t)

            val sUp = (win * cos(phiUp)).toFloat()
            val sDown = (win * cos(phiDown)).toFloat()

            // Interleaved stereo TX: L = Up-Chirp, R = Down-Chirp
            txStereoPcm[2 * n] = sUp
            txStereoPcm[2 * n + 1] = sDown

            upRefRe[n] = sUp
            downRefRe[n] = sDown
            energy += sUp * sUp
        }

        // Precompute conjugated FFT of both chirps for O(N log N) matched filtering
        fft(upRefRe, upRefIm, inverse = false)
        fft(downRefRe, downRefIm, inverse = false)
        val norm = 1f / max(1e-6f, energy)
        for (i in 0 until FFT_SIZE) {
            // Keep positive-frequency analytic band only (Hilbert matched filter)
            val freq = i.toFloat() * fs / FFT_SIZE
            val inBand = freq in (f0 - 400f)..(f1 + 400f)
            if (inBand) {
                upRefRe[i] *= norm; upRefIm[i] = -upRefIm[i] * norm
                downRefRe[i] *= norm; downRefIm[i] = -downRefIm[i] * norm
            } else {
                upRefRe[i] = 0f; upRefIm[i] = 0f
                downRefRe[i] = 0f; downRefIm[i] = 0f
            }
        }

        // Precompute autocorrelation PSF envelope for CLEAN deconvolution
        for (i in 0 until FFT_SIZE) {
            workRe[i] = upRefRe[i] * upRefRe[i] + upRefIm[i] * upRefIm[i]
            workIm[i] = 0f
        }
        fft(workRe, workIm, inverse = true)
        val peak = max(1e-9f, hypot(workRe[0], workIm[0]))
        for (offset in -32..32) {
            val idx = (offset + FFT_SIZE) and (FFT_SIZE - 1)
            psfEnv[offset + 32] = hypot(workRe[idx], workIm[idx]) / peak
        }
    }

    @SuppressLint("MissingPermission")
    fun start(): Boolean {
        if (isRunning) return true
        val am = context.getSystemService(Context.AUDIO_SERVICE) as? AudioManager
        val supportsUnprocessed = am?.getProperty(AudioManager.PROPERTY_SUPPORT_AUDIO_SOURCE_UNPROCESSED) == "true"
        usedUnprocessedSource = supportsUnprocessed
        val audioSource = if (supportsUnprocessed) {
            MediaRecorder.AudioSource.UNPROCESSED
        } else {
            MediaRecorder.AudioSource.VOICE_RECOGNITION
        }

        // Probe 96 kHz opportunistically, fall back to rock-solid 48 kHz on stock Android
        val candidateRates = intArrayOf(96000, 48000)
        for (rate in candidateRates) {
            val minRec = AudioRecord.getMinBufferSize(
                rate, AudioFormat.CHANNEL_IN_STEREO, AudioFormat.ENCODING_PCM_FLOAT
            )
            val minPlay = AudioTrack.getMinBufferSize(
                rate, AudioFormat.CHANNEL_OUT_STEREO, AudioFormat.ENCODING_PCM_FLOAT
            )
            if (minRec <= 0 || minPlay <= 0) continue

            try {
                val rec = AudioRecord.Builder()
                    .setAudioSource(audioSource)
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setSampleRate(rate)
                            .setChannelMask(AudioFormat.CHANNEL_IN_STEREO)
                            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                            .build()
                    )
                    .setBufferSizeInBytes(max(minRec * 2, FFT_SIZE * 2 * 4))
                    .build()

                val track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setSampleRate(rate)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                            .build()
                    )
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .setBufferSizeInBytes(max(minPlay * 2, FFT_SIZE * 2 * 4))
                    .build()

                if (rec.state == AudioRecord.STATE_INITIALIZED &&
                    track.state == AudioTrack.STATE_INITIALIZED
                ) {
                    if (rate == 96000) {
                        configureWaveforms(96000, 18500f, 30500f)
                    } else {
                        configureWaveforms(48000, 18000f, 23400f)
                    }
                    audioRecord = rec
                    audioTrack = track
                    resetCalibration()
                    rec.startRecording()
                    track.play()
                    isRunning = true
                    return true
                } else {
                    rec.release()
                    track.release()
                }
            } catch (_: Throwable) {
                // Fall through to 48 kHz
            }
        }
        return false
    }

    fun resetCalibration() {
        calibrationFrames = 0
        for (c in 0 until 4) {
            bleedRe[c].fill(0f)
            bleedIm[c].fill(0f)
        }
    }

    /**
     * Call once per sensing tick (~12–20 Hz) on a dedicated high-priority DSP thread.
     * Emits orthogonal MIMO chirps, captures stereo audio, computes 4 complex channels,
     * and runs Iterative CLEAN Deconvolution. Zero heap allocations.
     */
    fun processFrame(): Boolean {
        val track = audioTrack ?: return false
        val rec = audioRecord ?: return false

        val g = txGain.coerceIn(0f, 0.95f)
        for (i in txStereoPcm.indices) {
            txScaledPcm[i] = txStereoPcm[i] * g
        }
        track.write(txScaledPcm, 0, txScaledPcm.size, AudioTrack.WRITE_NON_BLOCKING)
        val read = rec.read(rxStereoPcm, 0, rxStereoPcm.size, AudioRecord.READ_BLOCKING)
        if (read < rxStereoPcm.size) return false

        return processStereoBuffer(rxStereoPcm)
    }

    /**
     * Pure-DSP entrypoint for both live hardware captures and unit tests (zero allocations).
     */
    internal fun processStereoBuffer(interleavedStereo: FloatArray): Boolean {
        if (interleavedStereo.size < FFT_SIZE * 2) return false

        for (i in 0 until FFT_SIZE) {
            mic0FftRe[i] = interleavedStereo[2 * i]
            mic0FftIm[i] = 0f
            mic1FftRe[i] = interleavedStereo[2 * i + 1]
            mic1FftIm[i] = 0f
        }
        fft(mic0FftRe, mic0FftIm, inverse = false)
        fft(mic1FftRe, mic1FftIm, inverse = false)

        // Compute 4 MIMO matched-filter channels:
        // 0: Up->Mic0 (LL), 1: Down->Mic0 (RL), 2: Up->Mic1 (LR), 3: Down->Mic1 (RR)
        correlateChannel(mic0FftRe, mic0FftIm, upRefRe, upRefIm, 0)
        correlateChannel(mic0FftRe, mic0FftIm, downRefRe, downRefIm, 1)
        correlateChannel(mic1FftRe, mic1FftIm, upRefRe, upRefIm, 2)
        correlateChannel(mic1FftRe, mic1FftIm, downRefRe, downRefIm, 3)

        // Update slow direct-path bleed model (first 10 frames ~0.5s fast, then ultra-slow tracking)
        val alpha = if (calibrationFrames < 10) 0.25f else 0.005f
        calibrationFrames++
        for (c in 0 until 4) {
            val re = mimoRe[c]
            val im = mimoIm[c]
            val bRe = bleedRe[c]
            val bIm = bleedIm[c]
            for (r in 0 until DIRECT_BLEED_BINS) {
                bRe[r] += alpha * (re[r] - bRe[r])
                bIm[r] += alpha * (im[r] - bIm[r])
                re[r] -= bRe[r]
                im[r] -= bIm[r]
            }
            runCleanDeconvolution(re, im, cleanAmp[c])
        }
        return true
    }

    private fun correlateChannel(
        rxRe: FloatArray,
        rxIm: FloatArray,
        refRe: FloatArray,
        refIm: FloatArray,
        chIdx: Int,
    ) {
        for (i in 0 until FFT_SIZE) {
            val a = rxRe[i]; val b = rxIm[i]
            val c = refRe[i]; val d = refIm[i]
            workRe[i] = a * c - b * d
            workIm[i] = a * d + b * c
        }
        fft(workRe, workIm, inverse = true)

        // Locate direct acoustic arrival peak (t = 0 alignment across OS audio buffer jitter)
        var peakIdx = 0
        var peakMag = -1f
        for (i in 0 until FFT_SIZE) {
            val m = workRe[i] * workRe[i] + workIm[i] * workIm[i]
            if (m > peakMag) {
                peakMag = m
                peakIdx = i
            }
        }

        val outRe = mimoRe[chIdx]
        val outIm = mimoIm[chIdx]
        for (r in 0 until RANGE_BINS) {
            val idx = (peakIdx + r) and (FFT_SIZE - 1)
            val rangeGain = 1f + 0.045f * r
            outRe[r] = workRe[idx] * rangeGain
            outIm[r] = workIm[idx] * rangeGain
        }
    }

    /**
     * Iterative 1D CLEAN: peels off primary bore-axis specular wall bounce & sidelobes
     * so secondary furniture/bodies behind or beside walls stand out cleanly.
     */
    internal fun runCleanDeconvolution(inRe: FloatArray, inIm: FloatArray, outClean: FloatArray) {
        outClean.fill(0f)
        for (r in 0 until RANGE_BINS) {
            residualRe[r] = inRe[r]
            residualIm[r] = inIm[r]
        }

        var floorSum = 0f
        val startNoise = RANGE_BINS - 40
        for (r in startNoise until RANGE_BINS) {
            floorSum += hypot(residualRe[r], residualIm[r])
        }
        val noiseFloor = max(1e-5f, floorSum / 40f)
        val threshold = noiseFloor * CLEAN_MIN_SNR_LINEAR

        for (iter in 0 until CLEAN_MAX_ITERS) {
            var bestBin = -1
            var bestMag = threshold
            for (r in DIRECT_BLEED_BINS until RANGE_BINS) {
                val mag = hypot(residualRe[r], residualIm[r])
                if (mag > bestMag) {
                    bestMag = mag
                    bestBin = r
                }
            }
            if (bestBin < 0) break

            val pRe = residualRe[bestBin] * CLEAN_LOOP_GAIN
            val pIm = residualIm[bestBin] * CLEAN_LOOP_GAIN
            outClean[bestBin] += bestMag * CLEAN_LOOP_GAIN

            // Subtract scaled complex PSF
            for (offset in -32..32) {
                val idx = bestBin + offset
                if (idx in 0 until RANGE_BINS) {
                    val w = psfEnv[offset + 32]
                    residualRe[idx] -= pRe * w
                    residualIm[idx] -= pIm * w
                }
            }

            // Softly suppress collinear 2r wall double-bounce artifact
            val doubleBounce = bestBin * 2
            if (doubleBounce in 0 until RANGE_BINS) {
                residualRe[doubleBounce] *= 0.45f
                residualIm[doubleBounce] *= 0.45f
            }
        }
    }

    private fun fft(re: FloatArray, im: FloatArray, inverse: Boolean) {
        val n = FFT_SIZE
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) {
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
        while (len <= n) {
            val half = len shr 1
            val step = n / len
            for (i in 0 until n step len) {
                var lutIdx = 0
                for (k in 0 until half) {
                    val wr = cosLut[lutIdx]
                    val wi = if (inverse) -sinLut[lutIdx] else sinLut[lutIdx]
                    val uRe = re[i + k]
                    val uIm = im[i + k]
                    val vRe = re[i + k + half] * wr - im[i + k + half] * wi
                    val vIm = re[i + k + half] * wi + im[i + k + half] * wr
                    re[i + k] = uRe + vRe
                    im[i + k] = uIm + vIm
                    re[i + k + half] = uRe - vRe
                    im[i + k + half] = uIm - vIm
                    lutIdx += step
                }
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

    fun stop() {
        isRunning = false
        runCatching { audioRecord?.stop(); audioRecord?.release() }
        runCatching { audioTrack?.stop(); audioTrack?.release() }
        audioRecord = null
        audioTrack = null
    }
}
