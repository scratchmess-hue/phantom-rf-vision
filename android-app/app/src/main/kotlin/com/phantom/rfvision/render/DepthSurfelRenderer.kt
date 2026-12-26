package com.phantom.rfvision.render

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Renders the camera-free Acoustic SAR depth buffer as a physically shaded
 * depth + surface-normal + edge-AO visor (LiDAR/ToF camera aesthetic)
 * with live micro-Doppler MTI life highlights. Zero heap allocations per frame.
 */
class DepthSurfelRenderer(
    private val outW: Int = 128,
    private val outH: Int = 96,
) {
    val bitmap: Bitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
    private val pixels = IntArray(outW * outH)

    fun render(
        depth: FloatArray,
        confidence: FloatArray,
        mti: FloatArray,
        srcW: Int,
        srcH: Int,
        minRangeM: Float = 0.35f,
        maxRangeM: Float = 5.20f,
    ): Bitmap {
        val invRange = 1f / (maxRangeM - minRangeM)
        // Virtual headlight + slightly elevated key light
        val lx = 0.25f; val ly = 0.45f; val lz = 0.86f

        for (py in 0 until outH) {
            val fy = (py.toFloat() / (outH - 1)) * (srcH - 1)
            for (px in 0 until outW) {
                val fx = (px.toFloat() / (outW - 1)) * (srcW - 1)
                val d = sampleBilinear(depth, srcW, srcH, fx, fy)
                val c = sampleBilinear(confidence, srcW, srcH, fx, fy)
                val m = sampleBilinear(mti, srcW, srcH, fx, fy)

                // Central-difference depth gradient -> 3D surface normal
                val dL = sampleBilinear(depth, srcW, srcH, max(0f, fx - 0.8f), fy)
                val dR = sampleBilinear(depth, srcW, srcH, min(srcW - 1f, fx + 0.8f), fy)
                val dU = sampleBilinear(depth, srcW, srcH, fx, max(0f, fy - 0.8f))
                val dD = sampleBilinear(depth, srcW, srcH, fx, min(srcH - 1f, fy + 0.8f))

                val dzdx = (dR - dL) * 2.2f
                val dzdy = (dD - dU) * 2.2f
                val invLen = 1f / sqrt(dzdx * dzdx + dzdy * dzdy + 1f)
                val nx = -dzdx * invLen
                val ny = -dzdy * invLen
                val nz = invLen

                // Lambertian shading + depth proximity fog + edge-crease highlight
                val lambert = max(0.18f, nx * lx + ny * ly + nz * lz)
                val depthProx = (1f - (d - minRangeM) * invRange).coerceIn(0.05f, 1f)
                val edgeCrease = (abs(dR - dL) + abs(dD - dU)).coerceIn(0f, 1.2f)
                val confGate = (0.25f + 0.75f * c).coerceIn(0f, 1f)

                val baseLuma = (lambert * (0.22f + 0.78f * depthProx) * confGate).coerceIn(0f, 1f)
                val edgeBoost = (edgeCrease * 0.45f * confGate).coerceIn(0f, 0.45f)

                // Honest masking: pixels with no coherent echo (low SAR confidence) or pinned at max range
                // render as void instead of a fake bright surface.
                if ((c < 0.12f || d > maxRangeM - 0.15f) && m < 0.15f) {
                    pixels[py * outW + px] = Color.rgb(4, 6, 10)
                    continue
                }

                val r = ((baseLuma * 0.78f + edgeBoost * 0.35f + m * 0.95f) * 255f).toInt().coerceIn(0, 255)
                val g = ((baseLuma * 0.94f + edgeBoost * 0.85f + m * 0.25f) * 255f).toInt().coerceIn(0, 255)
                val b = ((baseLuma * 1.00f + edgeBoost * 0.95f - m * 0.20f) * 255f).toInt().coerceIn(0, 255)

                pixels[py * outW + px] = Color.argb(255, r, g, b)
            }
        }
        bitmap.setPixels(pixels, 0, outW, 0, 0, outW, outH)
        return bitmap
    }

    private fun sampleBilinear(arr: FloatArray, w: Int, h: Int, fx: Float, fy: Float): Float {
        val x0 = fx.toInt().coerceIn(0, w - 1)
        val y0 = fy.toInt().coerceIn(0, h - 1)
        val x1 = min(x0 + 1, w - 1)
        val y1 = min(y0 + 1, h - 1)
        val tx = fx - x0
        val ty = fy - y0
        val v00 = arr[y0 * w + x0]
        val v10 = arr[y0 * w + x1]
        val v01 = arr[y1 * w + x0]
        val v11 = arr[y1 * w + x1]
        val top = v00 + tx * (v10 - v00)
        val bot = v01 + tx * (v11 - v01)
        return top + ty * (bot - top)
    }
}
