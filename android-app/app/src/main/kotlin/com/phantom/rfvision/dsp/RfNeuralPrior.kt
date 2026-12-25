package com.phantom.rfvision.dsp

import android.content.Context
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * 100% Offline On-Device Neural Pose Prior Engine.
 *
 * Loads real BatchNorm-folded PyTorch weights (`assets/rf_vision_weights.bin`) exported from
 * `rf_vision.model.RFVisionNet` and executes the exact 3-stage strided Conv2D encoder +
 * AdaptiveAvgPool2D + 2-layer MLP forward pass directly in pure Kotlin (zero native `.so` bloat).
 *
 * Standardized Input:
 *  - `tensor`: FloatArray of length 4 * 32 * 64 = 8192 in NCHW layout [Wi-Fi, mmWave/RTT, LTE, WCDMA/BLE]
 *  - `modalityMask`: FloatArray of length 4 (1f = active sensor, 0f = masked/unavailable)
 *
 * Output:
 *  - `FloatArray` of length 34 -> 17 normalized COCO keypoints (x, y) in [0, 1].
 */
class RfNeuralPrior {

    data class Weights(
        val c1W: FloatArray, val c1B: FloatArray, // (16, 4, 3, 3), (16)
        val c2W: FloatArray, val c2B: FloatArray, // (32, 16, 3, 3), (32)
        val c3W: FloatArray, val c3B: FloatArray, // (64, 32, 3, 3), (64)
        val fc1W: FloatArray, val fc1B: FloatArray, // (64, 64), (64)
        val fc2W: FloatArray, val fc2B: FloatArray, // (34, 64), (34)
    )

    @Volatile
    var weightsLoaded: Boolean = false
        private set

    private var weights: Weights? = null

    // Pre-allocated scratch activation buffers (zero per-frame GC allocation)
    private val maskedInput = FloatArray(4 * 32 * 64)
    private val act1 = FloatArray(16 * 16 * 32)
    private val act2 = FloatArray(32 * 8 * 16)
    private val act3 = FloatArray(64 * 4 * 8)
    private val pooled = FloatArray(64)
    private val hidden = FloatArray(64)
    private val outPose = FloatArray(34)

    fun loadFromAssets(context: Context, assetName: String = "rf_vision_weights.bin"): Boolean {
        return try {
            context.assets.open(assetName).use { loadFromStream(it) }
        } catch (_: Throwable) {
            weightsLoaded = false
            false
        }
    }

    fun loadFromStream(stream: InputStream): Boolean {
        val raw = stream.readBytes()
        if (raw.size < 12) return false
        if (raw[0] != 'P'.code.toByte() || raw[1] != 'H'.code.toByte() ||
            raw[2] != 'R'.code.toByte() || raw[3] != 'F'.code.toByte()
        ) {
            return false
        }
        val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        bb.position(4)
        val version = bb.int
        val numTensors = bb.int
        if (version != 1 || numTensors != 10) return false

        val tensors = ArrayList<FloatArray>(10)
        for (i in 0 until numTensors) {
            val ndim = bb.int
            var count = 1
            for (d in 0 until ndim) {
                count *= bb.int
            }
            val arr = FloatArray(count)
            for (k in 0 until count) {
                arr[k] = bb.float
            }
            tensors.add(arr)
        }

        weights = Weights(
            c1W = tensors[0], c1B = tensors[1],
            c2W = tensors[2], c2B = tensors[3],
            c3W = tensors[4], c3B = tensors[5],
            fc1W = tensors[6], fc1B = tensors[7],
            fc2W = tensors[8], fc2B = tensors[9],
        )
        weightsLoaded = true
        return true
    }

    /**
     * Execute forward inference on a standardized (4, 32, 64) modality tensor.
     * Returns null if weights are not loaded (caller falls back seamlessly to analytical IK).
     */
    fun inferPose(tensor4x32x64: FloatArray, modalityMask: FloatArray): FloatArray? {
        val w = weights ?: return null
        if (tensor4x32x64.size < 4 * 32 * 64 || modalityMask.size < 4) return null

        // Energy-preserving modality masking identical to PyTorch RFVisionNet.forward
        var activeSum = 0f
        for (m in 0 until 4) activeSum += modalityMask[m]
        val activeRatio = max(0.25f, activeSum / 4f)
        val invRatio = 1f / activeRatio

        val planeSize = 32 * 64
        for (c in 0 until 4) {
            val scale = modalityMask[c] * invRatio
            val base = c * planeSize
            if (scale == 0f) {
                java.util.Arrays.fill(maskedInput, base, base + planeSize, 0f)
            } else {
                for (i in 0 until planeSize) {
                    maskedInput[base + i] = tensor4x32x64[base + i] * scale
                }
            }
        }

        // Layer 1: Conv2d(4 -> 16, k=3, s=2, p=1) + ReLU -> (16, 16, 32)
        conv3x3Stride2Relu(maskedInput, 4, 32, 64, w.c1W, w.c1B, act1, 16)
        // Layer 2: Conv2d(16 -> 32, k=3, s=2, p=1) + ReLU -> (32, 8, 16)
        conv3x3Stride2Relu(act1, 16, 16, 32, w.c2W, w.c2B, act2, 32)
        // Layer 3: Conv2d(32 -> 64, k=3, s=2, p=1) + ReLU -> (64, 4, 8)
        conv3x3Stride2Relu(act2, 32, 8, 16, w.c3W, w.c3B, act3, 64)

        // AdaptiveAvgPool2d(1, 1) over (64, 4, 8)
        val spatial = 4 * 8
        val invSpatial = 1f / spatial
        for (c in 0 until 64) {
            var sum = 0f
            val base = c * spatial
            for (i in 0 until spatial) sum += act3[base + i]
            pooled[c] = sum * invSpatial
        }

        // Linear(64 -> 64) + ReLU
        for (o in 0 until 64) {
            var acc = w.fc1B[o]
            val row = o * 64
            for (i in 0 until 64) acc += w.fc1W[row + i] * pooled[i]
            hidden[o] = if (acc > 0f) acc else 0f
        }

        // Linear(64 -> 34) + Sigmoid
        for (o in 0 until 34) {
            var acc = w.fc2B[o]
            val row = o * 64
            for (i in 0 until 64) acc += w.fc2W[row + i] * hidden[i]
            val clamped = min(12f, max(-12f, acc))
            outPose[o] = 1f / (1f + exp(-clamped))
        }

        return outPose.copyOf()
    }

    private fun conv3x3Stride2Relu(
        input: FloatArray,
        inC: Int,
        inH: Int,
        inW: Int,
        weight: FloatArray,
        bias: FloatArray,
        output: FloatArray,
        outC: Int,
    ) {
        val outH = inH / 2
        val outW = inW / 2
        val inPlane = inH * inW
        val outPlane = outH * outW

        for (oc in 0 until outC) {
            val bVal = bias[oc]
            val wOcBase = oc * inC * 9
            val oOcBase = oc * outPlane
            for (oh in 0 until outH) {
                val ihCenter = oh * 2
                val oRowBase = oOcBase + oh * outW
                for (ow in 0 until outW) {
                    val iwCenter = ow * 2
                    var acc = bVal
                    for (ic in 0 until inC) {
                        val iPlaneBase = ic * inPlane
                        val wIcBase = wOcBase + ic * 9
                        for (kh in -1..1) {
                            val ih = ihCenter + kh
                            if (ih < 0 || ih >= inH) continue
                            val iRow = iPlaneBase + ih * inW
                            val wRow = wIcBase + (kh + 1) * 3
                            for (kw in -1..1) {
                                val iw = iwCenter + kw
                                if (iw < 0 || iw >= inW) continue
                                acc += input[iRow + iw] * weight[wRow + (kw + 1)]
                            }
                        }
                    }
                    output[oRowBase + ow] = if (acc > 0f) acc else 0f
                }
            }
        }
    }
}
