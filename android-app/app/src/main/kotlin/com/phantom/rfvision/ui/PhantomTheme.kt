package com.phantom.rfvision.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/**
 * PHANTOM // VISIONLESS VISION Design Tokens.
 *
 * Pitch-black obsidian void (`#030406` / `#040507`) illuminated only by
 * bioluminescent phosphor-cyan, bruised-violet, ghostly white-amber, and recording crimson.
 */
object PhantomColors {
    val VoidBlack = Color(0xFF030406)
    val ObsidianSurface = Color(0xFF040507)
    val GlassObsidian = Color(0xB8090C12)
    val GlassStroke = Color(0x4028E7FF)

    val PhosphorCyan = Color(0xFF00F0FF)
    val SpectralMint = Color(0xFF5CFFE6)
    val BruisedViolet = Color(0xFF7B2CBF)
    val DeepViolet = Color(0xFF3C096C)
    val GhostAmber = Color(0xFFFFC971)
    val SpectralWhite = Color(0xFFE8FAFF)

    val RecordCrimson = Color(0xFFFF2442)
    val MutedAsh = Color(0xFF7B8E9B)
    val DimLine = Color(0x3300E5FF)
}

private val PhantomColorScheme = darkColorScheme(
    primary = PhantomColors.PhosphorCyan,
    secondary = PhantomColors.BruisedViolet,
    tertiary = PhantomColors.GhostAmber,
    background = PhantomColors.VoidBlack,
    surface = PhantomColors.ObsidianSurface,
    onPrimary = PhantomColors.VoidBlack,
    onSecondary = PhantomColors.SpectralWhite,
    onBackground = PhantomColors.SpectralWhite,
    onSurface = PhantomColors.SpectralWhite,
    error = PhantomColors.RecordCrimson,
)

val PhantomTypography = Typography(
    displaySmall = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Light,
        fontSize = 26.sp,
        lineHeight = 34.sp,
        letterSpacing = 1.6.sp,
        color = PhantomColors.SpectralWhite,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Medium,
        fontSize = 15.sp,
        letterSpacing = 2.8.sp,
        color = PhantomColors.PhosphorCyan,
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        letterSpacing = 3.2.sp,
        color = PhantomColors.SpectralWhite,
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Normal,
        fontSize = 10.5.sp,
        letterSpacing = 1.4.sp,
        color = PhantomColors.MutedAsh,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.Monospace,
        fontWeight = FontWeight.Normal,
        fontSize = 11.5.sp,
        lineHeight = 16.sp,
        letterSpacing = 0.8.sp,
        color = PhantomColors.SpectralWhite,
    ),
)

@Composable
fun PhantomTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = PhantomColorScheme,
        typography = PhantomTypography,
        content = content,
    )
}
