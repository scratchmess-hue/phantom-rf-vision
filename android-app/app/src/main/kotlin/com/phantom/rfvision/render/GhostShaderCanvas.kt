package com.phantom.rfvision.render

import android.graphics.RuntimeShader
import android.os.Build
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ShaderBrush
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.unit.dp
import com.phantom.rfvision.dsp.PhantomFrame
import com.phantom.rfvision.dsp.SlamSceneState
import com.phantom.rfvision.ui.PhantomColors
import kotlin.math.sin

private const val PHANTOM_AGSL_SHADER = """
    uniform float2 iResolution;
    uniform float iTime;
    uniform float iEnergy;
    uniform float2 iFocus;

    float hash21(float2 p) {
        p = fract(p * float2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
    }

    half4 main(float2 fragCoord) {
        float2 uv = fragCoord / max(iResolution, float2(1.0, 1.0));
        float2 d = uv - iFocus;
        float dist = length(d * float2(1.0, iResolution.y / max(iResolution.x, 1.0)));

        float wave = sin(dist * 32.0 - iTime * 3.4) * exp(-dist * 3.6) * (0.025 + 0.075 * iEnergy);
        float shimmer = max(0.0, wave);
        float grain = (hash21(floor(fragCoord * 0.5) + floor(iTime * 24.0)) - 0.5) * (0.025 + 0.03 * iEnergy);

        float3 col = float3(0.0, 0.94, 1.0) * shimmer + float3(0.48, 0.17, 0.75) * max(0.0, -wave * 0.6);
        col += max(0.0, grain) * float3(0.45, 0.95, 1.0);
        float alpha = clamp(shimmer * 1.30 + max(0.0, grain) * 0.80, 0.0, 0.20);
        return half4(col * alpha, alpha);
    }
"""

/**
 * Full-Screen Interactive 3D Progressive SLAM & Bounce Viewport (`GhostShaderCanvas` v3.0).
 *
 * - Renders live 3D voxel house + acoustic bounce rays + dynamic MTI clusters at 60–120 FPS.
 * - Top-center Aura Dot surrounded by a razor-thin **4.0-second Scan-and-Build Progress Arc**.
 * - Supports live 3D IMU compass/tilt tracking + 1-finger 3D orbit (double-tap resets orbit).
 */
@Composable
fun GhostShaderCanvas(
    frame: PhantomFrame,
    slam: SlamSceneState,
    sarState: SarVisorState?,
    renderer: GhostRenderer,
    mode: VisionMode,
    sweepProgress: Float,
    epochPulse: Float,
    showCornerHud: Boolean,
    onFpsUpdated: (Int) -> Unit,
    onRevealTelemetry: () -> Unit,
    modifier: Modifier = Modifier,
) {
    var timeSec by remember { mutableFloatStateOf(0f) }
    var liveFps by remember { mutableIntStateOf(60) }
    var orbitYaw by remember { mutableFloatStateOf(0f) }
    var orbitPitch by remember { mutableFloatStateOf(0f) }
    var zoomScale by remember { mutableFloatStateOf(1.0f) }
    var cameraPreset by remember { mutableStateOf(CameraPreset.CHASE_3D) }

    LaunchedEffect(Unit) {
        var startNanos = 0L
        var fpsFrames = 0
        var fpsWindowStart = 0L
        while (true) {
            withFrameNanos { nanos ->
                if (startNanos == 0L) {
                    startNanos = nanos
                    fpsWindowStart = nanos
                }
                timeSec = ((nanos - startNanos) / 1_000_000_000.0).toFloat()
                fpsFrames++
                val elapsed = nanos - fpsWindowStart
                if (elapsed >= 1_000_000_000L) {
                    val measured = ((fpsFrames * 1_000_000_000L) / elapsed).toInt().coerceIn(1, 144)
                    liveFps = measured
                    onFpsUpdated(measured)
                    fpsFrames = 0
                    fpsWindowStart = nanos
                }
            }
        }
    }

    val agslShader = remember {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            try {
                RuntimeShader(PHANTOM_AGSL_SHADER)
            } catch (_: Throwable) {
                null
            }
        } else {
            null
        }
    }

    Box(modifier = modifier.fillMaxSize()) {
        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .pointerInput(Unit) {
                    detectTapGestures(
                        onDoubleTap = {
                            // Double-tap smoothly cycles 3D camera presets (CHASE 3D -> ISO 3D -> PLAN 2D) & resets orbit!
                            val presets = CameraPreset.entries
                            cameraPreset = presets[(cameraPreset.ordinal + 1) % presets.size]
                            orbitYaw = 0f
                            orbitPitch = 0f
                            zoomScale = 1.0f
                        },
                    )
                }
                .pointerInput(Unit) {
                    var topRightAccum = 0f
                    detectTransformGestures { centroid, pan, zoom, _ ->
                        if (centroid.x > size.width * 0.55f && centroid.y < size.height * 0.28f && zoom == 1f) {
                            topRightAccum += pan.y
                            if (topRightAccum > 62f) {
                                topRightAccum = 0f
                                onRevealTelemetry()
                            }
                        } else {
                            topRightAccum = 0f
                            orbitYaw = (orbitYaw + pan.x * 0.0042f).coerceIn(-2.5f, 2.5f)
                            orbitPitch = (orbitPitch + pan.y * 0.0030f).coerceIn(-0.40f, 0.70f)
                            if (zoom != 1f) {
                                zoomScale = (zoomScale * zoom).coerceIn(0.55f, 2.20f)
                            }
                        }
                    }
                },
        ) {
            val w = size.width.toInt()
            val h = size.height.toInt()
            drawIntoCanvas { canvas ->
                renderer.renderFrame(
                    canvas = canvas.nativeCanvas,
                    width = w,
                    height = h,
                    frame = frame,
                    slam = slam,
                    timeSec = timeSec,
                    mode = mode,
                    sweepProgress = sweepProgress,
                    epochPulse = epochPulse,
                    includeHud = showCornerHud,
                    fps = liveFps,
                    cameraState = Camera3DState(
                        orbitYawRad = orbitYaw,
                        orbitPitchRad = orbitPitch,
                        zoom = zoomScale,
                        preset = cameraPreset,
                    ),
                    sarState = sarState,
                )
            }

            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && agslShader != null) {
                agslShader.setFloatUniform("iResolution", size.width, size.height)
                agslShader.setFloatUniform("iTime", timeSec)
                agslShader.setFloatUniform("iEnergy", frame.fieldEnergy)
                agslShader.setFloatUniform("iFocus", 0.50f, 0.50f)
                drawRect(brush = ShaderBrush(agslShader), size = size)
            }
        }

        // Zero-Clutter Top-Center Aura Dot + Whisper-Thin 4-Second Progressive Build Ring
        val hasMover = slam.dynamicClusters.isNotEmpty()
        val pulseRate = if (hasMover) 6.5f else if (slam.sonarLocked) 3.0f else 1.8f
        val pulseVal = 0.5f + 0.5f * sin(timeSec * pulseRate)
        val dotColor = when {
            frame.telemetry.isCalibrating -> PhantomColors.GhostAmber
            hasMover -> PhantomColors.GhostAmber
            slam.sonarLocked -> PhantomColors.PhosphorCyan
            else -> PhantomColors.BruisedViolet
        }

        Canvas(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .statusBarsPadding()
                .padding(top = 12.dp)
                .size(40.dp),
        ) {
            val c = Offset(size.width / 2f, size.height / 2f)
            val arcPad = 4.dp.toPx()
            val arcSz = Size(size.width - arcPad * 2f, size.height - arcPad * 2f)
            // Background track of 4-second scan window
            drawArc(
                color = PhantomColors.PhosphorCyan.copy(alpha = 0.16f),
                startAngle = -90f,
                sweepAngle = 360f,
                useCenter = false,
                topLeft = Offset(arcPad, arcPad),
                size = arcSz,
                style = Stroke(width = 1.6.dp.toPx()),
            )
            // Active 4-second synthesis sweep progress arc
            drawArc(
                color = dotColor.copy(alpha = 0.82f),
                startAngle = -90f,
                sweepAngle = slam.epochProgress * 360f,
                useCenter = false,
                topLeft = Offset(arcPad, arcPad),
                size = arcSz,
                style = Stroke(width = 1.8.dp.toPx(), cap = StrokeCap.Round),
            )
            // Inner breathing aura dot
            val haloR = size.minDimension * (0.20f + 0.12f * pulseVal)
            drawCircle(
                brush = Brush.radialGradient(
                    colors = listOf(dotColor.copy(alpha = 0.72f), Color.Transparent),
                    center = c,
                    radius = haloR,
                ),
                radius = haloR,
                center = c,
            )
            drawCircle(
                color = dotColor.copy(alpha = 0.78f + 0.22f * pulseVal),
                radius = 3.2.dp.toPx(),
                center = c,
            )
        }
    }
}
