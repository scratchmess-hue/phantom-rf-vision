package com.phantom.rfvision.haptic

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager

/**
 * Tactile Phantom Haptics Engine.
 *
 * Translates invisible RF field locks, shutter captures, mode switches, and sonar sweeps into
 * eerie, restrained physical pulses via Android `VibrationEffect`.
 */
class HapticEngine(context: Context) {

    private val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        (context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager)?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
    }

    private var lastHeartbeatMs = 0L

    /** Soft double-thump "heartbeat" when a moving human presence locks on. */
    fun pulsePresenceHeartbeat() {
        val now = System.currentTimeMillis()
        if (now - lastHeartbeatMs < 2400L) return
        lastHeartbeatMs = now
        vibrateWaveform(
            timings = longArrayOf(0, 38, 105, 58),
            amplitudes = intArrayOf(0, 95, 0, 155),
        )
    }

    /** Crisp mechanical shutter click on lossless PNG capture. */
    fun pulseShutterSnap() {
        vibrateOneShot(22L, 210)
    }

    /** Deep crimson thud on MP4 recording start/stop. */
    fun pulseRecordToggle(started: Boolean) {
        if (started) {
            vibrateWaveform(longArrayOf(0, 45, 55, 30), intArrayOf(0, 180, 0, 120))
        } else {
            vibrateOneShot(34L, 140)
        }
    }

    /** Subtle glass click on Mode Orb cycle. */
    fun pulseModeTick() {
        vibrateOneShot(14L, 115)
    }

    /** Expanding low-frequency sonar wave during 1.5s Room Sweep re-zero. */
    fun pulseSonarSweep() {
        vibrateWaveform(
            timings = longArrayOf(0, 28, 70, 35, 90, 22),
            amplitudes = intArrayOf(0, 80, 0, 130, 0, 65),
        )
    }

    /** Short calibrated 35 ms mechanical impulse used during 4-second vibro-seismic surface probing. */
    fun pulseVibroSeismicChirp() {
        vibrateOneShot(35L, 145)
    }

    private var lastGuidePulseMs = 0L

    /**
     * Eyes-Free Ultrasonic Blind-Cane Proximity Tactile Guidance:
     * Pulses faster & stronger as a physical obstacle approaches inside 1.8 meters.
     */
    fun pulseObstacleGuide(distanceMeters: Float) {
        if (distanceMeters <= 0.05f || distanceMeters > 1.85f) return
        val now = System.currentTimeMillis()
        val intervalMs = (160f + ((distanceMeters - 0.35f) / 1.50f).coerceIn(0f, 1f) * 620f).toLong()
        if (now - lastGuidePulseMs < intervalMs) return
        lastGuidePulseMs = now
        val amp = (235f - ((distanceMeters - 0.35f) / 1.50f).coerceIn(0f, 1f) * 145f).toInt().coerceIn(75, 240)
        val dur = if (distanceMeters < 0.75f) 42L else 20L
        vibrateOneShot(dur, amp)
    }

    private fun vibrateOneShot(ms: Long, amplitude: Int) {
        val v = vibrator ?: return
        if (!v.hasVibrator()) return
        try {
            v.vibrate(VibrationEffect.createOneShot(ms, amplitude.coerceIn(1, 255)))
        } catch (_: Throwable) {
        }
    }

    private fun vibrateWaveform(timings: LongArray, amplitudes: IntArray) {
        val v = vibrator ?: return
        if (!v.hasVibrator()) return
        try {
            if (v.hasAmplitudeControl()) {
                v.vibrate(VibrationEffect.createWaveform(timings, amplitudes, -1))
            } else {
                v.vibrate(VibrationEffect.createWaveform(timings, -1))
            }
        } catch (_: Throwable) {
        }
    }
}
