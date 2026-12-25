package com.phantom.rfvision.ui

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/**
 * Launch Screen — "THE INVITATION" (2 Seconds to Magic).
 *
 * Pitch-black obsidian (`#040507`) canvas with drifting analog RF static, a slow breathing
 * phosphor-cyan sonar reticle, haunting minimalist monospace typography asking:
 *   "Would you like to see a Ghost?"
 * and one massive, unmistakable glowing touch target: `[ YES ]` (`TUNE THE SPECTRUM`).
 */
@Composable
fun InvitationOverlay(
    onAccept: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val infinite = rememberInfiniteTransition(label = "phantom_invite")
    val breath by infinite.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 3600, easing = LinearEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "breath",
    )
    val sweepAngle by infinite.animateFloat(
        initialValue = 0f,
        targetValue = 360f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 7200, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "sonar_angle",
    )
    val staticPhase by infinite.animateFloat(
        initialValue = 0f,
        targetValue = 100f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 4200, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "rf_static",
    )

    Box(
        modifier = modifier
            .fillMaxSize()
            .background(PhantomColors.ObsidianSurface),
    ) {
        // Background drifting RF static + breathing concentric sonar reticle
        Canvas(modifier = Modifier.fillMaxSize()) {
            val w = size.width
            val h = size.height
            val cx = w * 0.5f
            val cy = h * 0.42f

            // Subtle abyssal glow behind center reticle
            val auraR = w * (0.44f + 0.08f * breath)
            drawCircle(
                brush = Brush.radialGradient(
                    colors = listOf(
                        PhantomColors.PhosphorCyan.copy(alpha = 0.14f + 0.08f * breath),
                        PhantomColors.BruisedViolet.copy(alpha = 0.07f),
                        Color.Transparent,
                    ),
                    center = Offset(cx, cy),
                    radius = auraR,
                ),
                radius = auraR,
                center = Offset(cx, cy),
            )

            // Concentric breathing phosphor rings
            val baseR = w * 0.20f
            for (ring in 1..3) {
                val r = baseR * ring * (0.94f + 0.08f * breath)
                val alpha = (0.34f - ring * 0.09f) + 0.08f * breath
                drawCircle(
                    color = PhantomColors.PhosphorCyan.copy(alpha = alpha.coerceIn(0.05f, 0.45f)),
                    radius = r,
                    center = Offset(cx, cy),
                    style = Stroke(width = if (ring == 1) 1.8.dp.toPx() else 1.dp.toPx()),
                )
            }

            // Slow radar reticle hairline cross & rotating sweep vector
            val rad = (sweepAngle * PI / 180.0).toFloat()
            val maxR = baseR * 3.1f
            drawLine(
                color = PhantomColors.PhosphorCyan.copy(alpha = 0.14f),
                start = Offset(cx - maxR, cy),
                end = Offset(cx + maxR, cy),
                strokeWidth = 1f,
            )
            drawLine(
                color = PhantomColors.PhosphorCyan.copy(alpha = 0.14f),
                start = Offset(cx, cy - maxR),
                end = Offset(cx, cy + maxR),
                strokeWidth = 1f,
            )
            drawLine(
                brush = Brush.linearGradient(
                    colors = listOf(
                        PhantomColors.PhosphorCyan.copy(alpha = 0.65f),
                        Color.Transparent,
                    ),
                    start = Offset(cx, cy),
                    end = Offset(cx + cos(rad) * maxR, cy + sin(rad) * maxR),
                ),
                start = Offset(cx, cy),
                end = Offset(cx + cos(rad) * maxR, cy + sin(rad) * maxR),
                strokeWidth = 2.dp.toPx(),
            )

            // Center pulsing pupil dot
            drawCircle(
                color = PhantomColors.PhosphorCyan.copy(alpha = 0.65f + 0.35f * breath),
                radius = (3.5f + 2f * breath).dp.toPx(),
                center = Offset(cx, cy),
            )

            // Ultra-subtle drifting analog RF static motes
            val tick = staticPhase.toInt()
            for (i in 0 until 64) {
                val seed = (i * 2654435761L xor (tick * 1597334677L)).toInt()
                val mx = ((seed and 0xFFFF) / 65535f) * w
                val my = (((seed ushr 16) and 0xFFFF) / 65535f) * h
                val a = 0.04f + ((seed ushr 8) and 0x1F) / 220f
                drawCircle(
                    color = PhantomColors.SpectralWhite.copy(alpha = a),
                    radius = 1.2f,
                    center = Offset(mx, my),
                )
            }
        }

        // Minimal haunting typography + massive glowing [ YES ] trigger
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 32.dp, vertical = 56.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Bottom,
        ) {
            Text(
                text = "PHANTOM // VISIONLESS VISION",
                fontFamily = FontFamily.Monospace,
                fontSize = 11.sp,
                letterSpacing = 3.2.sp,
                color = PhantomColors.PhosphorCyan.copy(alpha = 0.68f),
                textAlign = TextAlign.Center,
            )

            Spacer(modifier = Modifier.height(18.dp))

            Text(
                text = "Would you like to\nsee a Ghost?",
                fontFamily = FontFamily.Monospace,
                fontWeight = FontWeight.Light,
                fontSize = 27.sp,
                lineHeight = 38.sp,
                letterSpacing = 1.4.sp,
                color = PhantomColors.SpectralWhite.copy(alpha = 0.94f),
                textAlign = TextAlign.Center,
            )

            Spacer(modifier = Modifier.height(42.dp))

            // Massive unmistakable softly glowing touch target
            val buttonShape = RoundedCornerShape(999.dp)
            Box(
                modifier = Modifier
                    .size(width = 236.dp, height = 68.dp)
                    .clip(buttonShape)
                    .background(
                        Brush.horizontalGradient(
                            colors = listOf(
                                PhantomColors.PhosphorCyan.copy(alpha = 0.14f + 0.08f * breath),
                                PhantomColors.BruisedViolet.copy(alpha = 0.16f + 0.06f * breath),
                                PhantomColors.PhosphorCyan.copy(alpha = 0.14f + 0.08f * breath),
                            ),
                        ),
                    )
                    .border(
                        width = 1.4.dp,
                        color = PhantomColors.PhosphorCyan.copy(alpha = 0.55f + 0.35f * breath),
                        shape = buttonShape,
                    )
                    .semantics { contentDescription = "YES - Tune the Spectrum" }
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                        onClick = onAccept,
                    ),
                contentAlignment = Alignment.Center,
            ) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(
                        text = "[ YES ]",
                        fontFamily = FontFamily.Monospace,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 18.sp,
                        letterSpacing = 5.sp,
                        color = PhantomColors.SpectralWhite,
                    )
                    Spacer(modifier = Modifier.height(2.dp))
                    Text(
                        text = "TUNE THE SPECTRUM",
                        fontFamily = FontFamily.Monospace,
                        fontSize = 9.5.sp,
                        letterSpacing = 2.4.sp,
                        color = PhantomColors.PhosphorCyan.copy(alpha = 0.78f),
                    )
                }
            }

            Spacer(modifier = Modifier.height(44.dp))
        }
    }
}
