package com.phantom.rfvision.ui

import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.phantom.rfvision.render.VisionMode
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * The 3-Control Floating Bottom Dock ("Toddler-Easy Surface").
 *
 * - **Left — Mode Orb:** Tap to cycle `GHOST -> HEAT -> MESH -> BONES`.
 * - **Center — Shutter Ring:**
 *     - Single tap (< 340 ms): Crisp white-cyan flash → 100% lossless `.PNG` to Gallery.
 *     - Press & Hold (>= 340 ms): Turns eerie crimson & pulses smoothly → records `.MP4` video;
 *       release to save & offer 1-tap Share pill.
 * - **Right — Room Sweep (Re-Zero):** Sends a 1.5s sonar sweep ring across the viewport to
 *   re-calibrate the room's static RF baseline.
 */
@Composable
fun ToddlerSimpleDock(
    mode: VisionMode,
    isRecording: Boolean,
    isSweeping: Boolean,
    onCycleMode: () -> Unit,
    onSnapPng: () -> Unit,
    onStartRecord: () -> Unit,
    onStopRecord: () -> Unit,
    onRoomSweep: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val infinite = rememberInfiniteTransition(label = "dock_pulse")
    val recPulse by infinite.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 820, easing = LinearEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "rec_pulse",
    )
    val ringColor by animateColorAsState(
        targetValue = if (isRecording) PhantomColors.RecordCrimson else PhantomColors.PhosphorCyan,
        animationSpec = tween(220),
        label = "shutter_color",
    )
    val shutterScale by animateFloatAsState(
        targetValue = if (isRecording) 1.12f else 1.0f,
        animationSpec = tween(200),
        label = "shutter_scale",
    )

    Box(
        modifier = modifier
            .fillMaxWidth()
            .navigationBarsPadding()
            .padding(bottom = 26.dp, start = 28.dp, end = 28.dp),
        contentAlignment = Alignment.Center,
    ) {
        Row(
            modifier = Modifier
                .clip(RoundedCornerShape(44.dp))
                .background(PhantomColors.GlassObsidian)
                .border(
                    width = 1.dp,
                    color = if (isRecording) {
                        PhantomColors.RecordCrimson.copy(alpha = 0.55f)
                    } else {
                        PhantomColors.GlassStroke
                    },
                    shape = RoundedCornerShape(44.dp),
                )
                .padding(horizontal = 24.dp, vertical = 14.dp),
            horizontalArrangement = Arrangement.spacedBy(34.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            // 1. LEFT — MODE ORB
            ModeOrbButton(
                mode = mode,
                onClick = onCycleMode,
            )

            // 2. CENTER — SHUTTER RING (Tap = Lossless PNG | Hold = MP4 Record)
            Box(
                modifier = Modifier
                    .size(76.dp)
                    .scale(shutterScale)
                    .clip(CircleShape)
                    .semantics {
                        contentDescription = if (isRecording) {
                            "Recording Video - Release or Tap to Stop"
                        } else {
                            "Shutter Ring - Tap for Lossless PNG, Hold for MP4 Video"
                        }
                    }
                    .pointerInput(isRecording) {
                        awaitEachGesture {
                            awaitFirstDown(requireUnconsumed = false)
                            if (isRecording) {
                                // If recording was started via external trigger, tapping stops it
                                waitForUpOrCancellation()
                                onStopRecord()
                            } else {
                                // Wait up to 340 ms for quick tap (PNG); holding starts MP4 recording
                                val quickUp = withTimeoutOrNull(340L) {
                                    waitForUpOrCancellation()
                                }
                                if (quickUp != null) {
                                    onSnapPng()
                                } else {
                                    onStartRecord()
                                    waitForUpOrCancellation()
                                    onStopRecord()
                                }
                            }
                        }
                    },
                contentAlignment = Alignment.Center,
            ) {
                Canvas(modifier = Modifier.size(76.dp)) {
                    val c = Offset(size.width / 2f, size.height / 2f)
                    val outerR = size.minDimension * 0.44f

                    // Outer spectral aura while recording
                    if (isRecording) {
                        drawCircle(
                            brush = Brush.radialGradient(
                                colors = listOf(
                                    PhantomColors.RecordCrimson.copy(alpha = 0.45f * (0.6f + 0.4f * recPulse)),
                                    Color.Transparent,
                                ),
                                center = c,
                                radius = size.minDimension * 0.50f,
                            ),
                            radius = size.minDimension * 0.50f,
                            center = c,
                        )
                    }

                    // Crisp outer tactile ring
                    drawCircle(
                        color = ringColor.copy(alpha = if (isRecording) 0.85f + 0.15f * recPulse else 0.92f),
                        radius = outerR,
                        center = c,
                        style = Stroke(width = 3.dp.toPx()),
                    )

                    if (isRecording) {
                        // Pulsing crimson stop core
                        val sq = size.minDimension * (0.28f + 0.03f * recPulse)
                        drawRoundRect(
                            color = PhantomColors.RecordCrimson,
                            topLeft = Offset(c.x - sq / 2f, c.y - sq / 2f),
                            size = Size(sq, sq),
                            cornerRadius = CornerRadius(6.dp.toPx(), 6.dp.toPx()),
                        )
                    } else {
                        // Inner phosphor-white shutter core
                        drawCircle(
                            brush = Brush.radialGradient(
                                colors = listOf(
                                    PhantomColors.SpectralWhite,
                                    PhantomColors.PhosphorCyan.copy(alpha = 0.82f),
                                ),
                                center = c,
                                radius = outerR * 0.72f,
                            ),
                            radius = outerR * 0.68f,
                            center = c,
                        )
                    }
                }
            }

            // 3. RIGHT — ROOM SWEEP (RE-ZERO)
            SonarSweepButton(
                isSweeping = isSweeping,
                onClick = onRoomSweep,
            )
        }
    }
}

@Composable
private fun ModeOrbButton(
    mode: VisionMode,
    onClick: () -> Unit,
) {
    val orbColor = when (mode) {
        VisionMode.GHOST -> PhantomColors.PhosphorCyan
        VisionMode.HEAT -> PhantomColors.GhostAmber
        VisionMode.MESH -> PhantomColors.BruisedViolet
        VisionMode.SPECTRUM -> PhantomColors.SpectralMint
        VisionMode.LIDAR_VIEW -> Color(0xFF7BE8FF)
        VisionMode.BONES -> PhantomColors.SpectralWhite
    }

    Box(
        modifier = Modifier
            .size(56.dp)
            .clip(CircleShape)
            .background(Color(0x550C121B))
            .border(1.dp, orbColor.copy(alpha = 0.55f), CircleShape)
            .semantics { contentDescription = "Mode Orb - Current Mode ${mode.label}" }
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
                onClick = onClick,
            ),
        contentAlignment = Alignment.Center,
    ) {
        Canvas(modifier = Modifier.size(30.dp)) {
            val c = Offset(size.width / 2f, size.height / 2f)
            val r = size.minDimension * 0.42f
            when (mode) {
                VisionMode.GHOST -> {
                    // Fused orb + halo
                    drawCircle(orbColor.copy(alpha = 0.25f), radius = r, center = c)
                    drawCircle(orbColor, radius = r, center = c, style = Stroke(1.6.dp.toPx()))
                    drawCircle(PhantomColors.SpectralWhite, radius = r * 0.36f, center = c)
                }
                VisionMode.HEAT -> {
                    // Bioluminescent thermal rings
                    drawCircle(PhantomColors.BruisedViolet.copy(alpha = 0.45f), radius = r, center = c)
                    drawCircle(PhantomColors.PhosphorCyan.copy(alpha = 0.7f), radius = r * 0.68f, center = c)
                    drawCircle(PhantomColors.GhostAmber, radius = r * 0.34f, center = c)
                }
                VisionMode.MESH -> {
                    // 3x3 wireframe grid glyph
                    val step = size.minDimension / 3f
                    for (i in 0..2) {
                        val pos = step * 0.5f + i * step
                        drawLine(orbColor, Offset(pos, step * 0.3f), Offset(pos, size.height - step * 0.3f), 1.5.dp.toPx())
                        drawLine(orbColor, Offset(step * 0.3f, pos), Offset(size.width - step * 0.3f, pos), 1.5.dp.toPx())
                    }
                }
                VisionMode.SPECTRUM -> {
                    // Machine-vision 5-bar RF/ultrasonic waterfall spectrogram glyph
                    val heights = floatArrayOf(0.38f, 0.82f, 0.56f, 0.94f, 0.44f)
                    val barW = size.width / 6.5f
                    val baseY = size.height * 0.86f
                    for (i in heights.indices) {
                        val x = barW * (i + 1.25f)
                        val barH = size.height * 0.72f * heights[i]
                        val col = if (i == 1 || i == 3) PhantomColors.GhostAmber else orbColor
                        drawLine(
                            color = col,
                            start = Offset(x, baseY),
                            end = Offset(x, baseY - barH),
                            strokeWidth = 2.2.dp.toPx(),
                        )
                    }
                }
                VisionMode.LIDAR_VIEW -> {
                    // Camera-like depth-visor frustum reticle + surface-normal diamond
                    val pad = size.minDimension * 0.14f
                    val box = size.minDimension - pad * 2f
                    drawRoundRect(
                        color = orbColor,
                        topLeft = Offset(pad, pad),
                        size = Size(box, box),
                        cornerRadius = CornerRadius(4.dp.toPx(), 4.dp.toPx()),
                        style = Stroke(1.6.dp.toPx()),
                    )
                    drawCircle(orbColor.copy(alpha = 0.35f), radius = r * 0.50f, center = c)
                    drawCircle(PhantomColors.SpectralWhite, radius = r * 0.20f, center = c)
                }
                VisionMode.BONES -> {
                    // Minimal skeletal glyph (head + spine + limbs)
                    drawCircle(orbColor, radius = r * 0.28f, center = Offset(c.x, c.y - r * 0.62f), style = Stroke(1.6.dp.toPx()))
                    drawLine(orbColor, Offset(c.x, c.y - r * 0.32f), Offset(c.x, c.y + r * 0.32f), 1.8.dp.toPx())
                    drawLine(orbColor, Offset(c.x - r * 0.58f, c.y - r * 0.12f), Offset(c.x + r * 0.58f, c.y - r * 0.12f), 1.6.dp.toPx())
                    drawLine(orbColor, Offset(c.x, c.y + r * 0.32f), Offset(c.x - r * 0.45f, c.y + r * 0.85f), 1.6.dp.toPx())
                    drawLine(orbColor, Offset(c.x, c.y + r * 0.32f), Offset(c.x + r * 0.45f, c.y + r * 0.85f), 1.6.dp.toPx())
                }
            }
        }
    }
}

@Composable
private fun SonarSweepButton(
    isSweeping: Boolean,
    onClick: () -> Unit,
) {
    val accent = if (isSweeping) PhantomColors.GhostAmber else PhantomColors.PhosphorCyan
    Box(
        modifier = Modifier
            .size(56.dp)
            .clip(CircleShape)
            .background(Color(0x550C121B))
            .border(1.dp, accent.copy(alpha = 0.55f), CircleShape)
            .semantics { contentDescription = "Room Sweep Re-Zero" }
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
                onClick = onClick,
            ),
        contentAlignment = Alignment.Center,
    ) {
        Canvas(modifier = Modifier.size(30.dp)) {
            val c = Offset(size.width / 2f, size.height / 2f)
            val r = size.minDimension * 0.44f
            drawCircle(accent.copy(alpha = 0.42f), radius = r, center = c, style = Stroke(1.3.dp.toPx()))
            drawCircle(accent.copy(alpha = 0.75f), radius = r * 0.58f, center = c, style = Stroke(1.5.dp.toPx()))
            val ang = (-40.0 * PI / 180.0).toFloat()
            drawLine(
                color = accent,
                start = c,
                end = Offset(c.x + cos(ang) * r, c.y + sin(ang) * r),
                strokeWidth = 1.8.dp.toPx(),
            )
            drawCircle(PhantomColors.SpectralWhite, radius = 2.4.dp.toPx(), center = c)
        }
    }
}
