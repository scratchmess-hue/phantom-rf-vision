package com.phantom.rfvision.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.phantom.rfvision.dsp.PhantomFrame
import com.phantom.rfvision.dsp.SlamSceneState
import com.phantom.rfvision.export.ExportResult
import com.phantom.rfvision.render.GhostRenderer
import com.phantom.rfvision.render.GhostShaderCanvas
import com.phantom.rfvision.render.SarVisorState
import com.phantom.rfvision.render.VisionMode
import com.phantom.rfvision.sensor.SonarPowerMode
import kotlinx.coroutines.delay

/**
 * Complete State-Driven PHANTOM v5.0 Semantic 3D Spatial & Machine-Spectrum Screen.
 * Zero simulator, zero fake ghosts — 100% live Ultrasonic + RF + Magnetometer + Vibro-Seismic + IMU.
 */
@Composable
fun PhantomScreen(
    hasAcceptedInvitation: Boolean,
    frame: PhantomFrame,
    slam: SlamSceneState,
    sarState: SarVisorState?,
    renderer: GhostRenderer,
    mode: VisionMode,
    isRecording: Boolean,
    recordingSeconds: Int,
    sonarPowerMode: SonarPowerMode,
    blindGuideEnabled: Boolean,
    lastExport: ExportResult?,
    shutterFlashTrigger: Int,
    sweepTrigger: Int,
    epochCommitTrigger: Int,
    onAcceptInvitation: () -> Unit,
    onCycleMode: () -> Unit,
    onSnapPng: () -> Unit,
    onStartRecord: () -> Unit,
    onStopRecord: () -> Unit,
    onRoomSweep: () -> Unit,
    onCycleSonarPower: () -> Unit,
    onToggleBlindGuide: () -> Unit,
    onShareExport: (ExportResult) -> Unit,
    onDismissExport: () -> Unit,
) {
    var liveFps by remember { mutableIntStateOf(60) }
    var telemetryDrawerOpen by remember { mutableStateOf(false) }
    var showCornerHud by remember { mutableStateOf(false) }

    var modeToastVisible by remember { mutableStateOf(false) }
    LaunchedEffect(mode, hasAcceptedInvitation) {
        if (hasAcceptedInvitation) {
            modeToastVisible = true
            delay(1150L)
            modeToastVisible = false
        }
    }

    val flashAlpha = remember { Animatable(0f) }
    LaunchedEffect(shutterFlashTrigger) {
        if (shutterFlashTrigger > 0) {
            flashAlpha.snapTo(0.88f)
            flashAlpha.animateTo(0f, animationSpec = tween(durationMillis = 320))
        }
    }

    val sweepProgress = remember { Animatable(0f) }
    LaunchedEffect(sweepTrigger) {
        if (sweepTrigger > 0) {
            sweepProgress.snapTo(0.001f)
            sweepProgress.animateTo(1f, animationSpec = tween(durationMillis = 1500, easing = LinearEasing))
            sweepProgress.snapTo(0f)
        }
    }

    // Subtle 4.0-second epoch commit expanding 3D wave
    val epochPulse = remember { Animatable(0f) }
    LaunchedEffect(epochCommitTrigger) {
        if (epochCommitTrigger > 0) {
            epochPulse.snapTo(0.001f)
            epochPulse.animateTo(1f, animationSpec = tween(durationMillis = 1100, easing = LinearEasing))
            epochPulse.snapTo(0f)
        }
    }

    LaunchedEffect(lastExport) {
        if (lastExport != null) {
            delay(5500L)
            onDismissExport()
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(PhantomColors.VoidBlack),
    ) {
        GhostShaderCanvas(
            frame = frame,
            slam = slam,
            sarState = sarState,
            renderer = renderer,
            mode = mode,
            sweepProgress = sweepProgress.value,
            epochPulse = epochPulse.value,
            showCornerHud = showCornerHud,
            onFpsUpdated = { liveFps = it },
            onRevealTelemetry = { telemetryDrawerOpen = true },
            modifier = Modifier.fillMaxSize(),
        )

        if (hasAcceptedInvitation) {
            // Brief 1-word realm fade-out label
            AnimatedVisibility(
                visible = modeToastVisible,
                enter = fadeIn(tween(150)),
                exit = fadeOut(tween(420)),
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .statusBarsPadding()
                    .padding(top = 58.dp),
            ) {
                Text(
                    text = mode.label,
                    fontFamily = FontFamily.Monospace,
                    fontWeight = FontWeight.Light,
                    fontSize = 15.sp,
                    letterSpacing = 7.sp,
                    color = PhantomColors.SpectralWhite.copy(alpha = 0.85f),
                )
            }

            AnimatedVisibility(
                visible = isRecording,
                enter = fadeIn(tween(160)),
                exit = fadeOut(tween(180)),
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .statusBarsPadding()
                    .padding(top = 18.dp, start = 20.dp),
            ) {
                Row(
                    modifier = Modifier
                        .clip(RoundedCornerShape(999.dp))
                        .background(Color(0xB0160409))
                        .border(1.dp, PhantomColors.RecordCrimson.copy(alpha = 0.7f), RoundedCornerShape(999.dp))
                        .padding(horizontal = 12.dp, vertical = 5.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Box(
                        modifier = Modifier
                            .size(8.dp)
                            .clip(RoundedCornerShape(4.dp))
                            .background(PhantomColors.RecordCrimson),
                    )
                    Spacer(modifier = Modifier.width(7.dp))
                    val mins = recordingSeconds / 60
                    val secs = recordingSeconds % 60
                    Text(
                        text = "REC %02d:%02d".format(mins, secs),
                        fontFamily = FontFamily.Monospace,
                        fontSize = 10.sp,
                        letterSpacing = 1.8.sp,
                        color = PhantomColors.SpectralWhite,
                    )
                }
            }

            AnimatedVisibility(
                visible = lastExport != null,
                enter = fadeIn(tween(180)) + slideInVertically { it / 3 },
                exit = fadeOut(tween(300)),
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .padding(bottom = 148.dp, start = 24.dp, end = 24.dp),
            ) {
                lastExport?.let { exp ->
                    Row(
                        modifier = Modifier
                            .clip(RoundedCornerShape(22.dp))
                            .background(PhantomColors.GlassObsidian)
                            .border(1.dp, PhantomColors.PhosphorCyan.copy(alpha = 0.55f), RoundedCornerShape(22.dp))
                            .padding(horizontal = 12.dp, vertical = 9.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        exp.previewBitmap?.let { bmp ->
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = "Saved PNG Preview",
                                contentScale = ContentScale.Crop,
                                modifier = Modifier
                                    .size(width = 34.dp, height = 46.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .border(0.8.dp, PhantomColors.PhosphorCyan.copy(alpha = 0.5f), RoundedCornerShape(8.dp)),
                            )
                            Spacer(modifier = Modifier.width(10.dp))
                        }
                        Column(modifier = Modifier.padding(end = 12.dp)) {
                            Text(
                                text = if (exp.mimeType == "image/png") "LOSSLESS PNG SAVED" else "MP4 SAVED",
                                fontFamily = FontFamily.Monospace,
                                fontSize = 10.5.sp,
                                fontWeight = FontWeight.SemiBold,
                                letterSpacing = 1.6.sp,
                                color = PhantomColors.PhosphorCyan,
                            )
                            Text(
                                text = exp.displayName,
                                fontFamily = FontFamily.Monospace,
                                fontSize = 9.5.sp,
                                color = PhantomColors.MutedAsh,
                            )
                        }
                        Box(
                            modifier = Modifier
                                .clip(RoundedCornerShape(14.dp))
                                .background(PhantomColors.PhosphorCyan.copy(alpha = 0.18f))
                                .border(1.dp, PhantomColors.PhosphorCyan.copy(alpha = 0.65f), RoundedCornerShape(14.dp))
                                .semantics { contentDescription = "Share Capture" }
                                .clickable { onShareExport(exp) }
                                .padding(horizontal = 14.dp, vertical = 8.dp),
                        ) {
                            Text(
                                text = "SHARE",
                                fontFamily = FontFamily.Monospace,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.SemiBold,
                                letterSpacing = 1.8.sp,
                                color = PhantomColors.SpectralWhite,
                            )
                        }
                    }
                }
            }

            ToddlerSimpleDock(
                mode = mode,
                isRecording = isRecording,
                isSweeping = sweepProgress.value > 0f,
                onCycleMode = onCycleMode,
                onSnapPng = onSnapPng,
                onStartRecord = onStartRecord,
                onStopRecord = onStopRecord,
                onRoomSweep = onRoomSweep,
                modifier = Modifier.align(Alignment.BottomCenter),
            )

            AnimatedVisibility(
                visible = telemetryDrawerOpen,
                enter = slideInVertically(tween(240)) { -it } + fadeIn(tween(200)),
                exit = slideOutVertically(tween(220)) { -it } + fadeOut(tween(180)),
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .fillMaxWidth(),
            ) {
                SecretTelemetryDrawer(
                    frame = frame,
                    slam = slam,
                    mode = mode,
                    fps = liveFps,
                    showCornerHud = showCornerHud,
                    sonarPowerMode = sonarPowerMode,
                    blindGuideEnabled = blindGuideEnabled,
                    onToggleHud = { showCornerHud = !showCornerHud },
                    onCycleSonarPower = onCycleSonarPower,
                    onToggleBlindGuide = onToggleBlindGuide,
                    onHide = { telemetryDrawerOpen = false },
                )
            }
        }

        if (flashAlpha.value > 0.01f) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(PhantomColors.SpectralWhite.copy(alpha = flashAlpha.value)),
            )
        }

        AnimatedVisibility(
            visible = !hasAcceptedInvitation,
            exit = fadeOut(tween(650)),
            modifier = Modifier.fillMaxSize(),
        ) {
            InvitationOverlay(onAccept = onAcceptInvitation)
        }
    }
}

@Composable
private fun SecretTelemetryDrawer(
    frame: PhantomFrame,
    slam: SlamSceneState,
    mode: VisionMode,
    fps: Int,
    showCornerHud: Boolean,
    sonarPowerMode: SonarPowerMode,
    blindGuideEnabled: Boolean,
    onToggleHud: () -> Unit,
    onCycleSonarPower: () -> Unit,
    onToggleBlindGuide: () -> Unit,
    onHide: () -> Unit,
) {
    val t = frame.telemetry
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(Color(0xEA05070B))
            .border(width = 0.8.dp, color = PhantomColors.DimLine)
            .statusBarsPadding()
            .pointerInput(Unit) {
                var upAccum = 0f
                detectVerticalDragGestures(
                    onDragStart = { upAccum = 0f },
                    onVerticalDrag = { _, dragAmount ->
                        upAccum += dragAmount
                        if (upAccum < -48f) onHide()
                    },
                )
            }
            .padding(horizontal = 18.dp, vertical = 14.dp)
            .semantics { contentDescription = "Pro RF Telemetry Drawer" },
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "3D SLAM // EPOCH #${slam.epochIndex} · ${mode.label}",
                fontFamily = FontFamily.Monospace,
                fontSize = 10.5.sp,
                fontWeight = FontWeight.SemiBold,
                letterSpacing = 1.6.sp,
                color = PhantomColors.PhosphorCyan,
            )
            Text(
                text = if (slam.mtiStabilized) "MTI:STEADY" else "MTI:PAN-GATE",
                fontFamily = FontFamily.Monospace,
                fontSize = 9.0.sp,
                letterSpacing = 1.0.sp,
                color = if (slam.mtiStabilized) PhantomColors.SpectralMint else PhantomColors.GhostAmber,
            )
        }

        Spacer(modifier = Modifier.height(6.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "[ ${sonarPowerMode.label} ]",
                fontFamily = FontFamily.Monospace,
                fontSize = 9.5.sp,
                letterSpacing = 0.9.sp,
                color = when (sonarPowerMode) {
                    SonarPowerMode.MAX -> PhantomColors.PhosphorCyan
                    SonarPowerMode.PET_SAFE -> PhantomColors.SpectralMint
                    SonarPowerMode.MUTE -> PhantomColors.MutedAsh
                },
                modifier = Modifier
                    .semantics { contentDescription = "Cycle Ultrasonic Sonar Power Mode" }
                    .clickable { onCycleSonarPower() }
                    .padding(horizontal = 3.dp, vertical = 4.dp),
            )
            Text(
                text = if (blindGuideEnabled) "[ GUIDE:ON ]" else "[ GUIDE:OFF ]",
                fontFamily = FontFamily.Monospace,
                fontSize = 9.5.sp,
                letterSpacing = 0.9.sp,
                color = if (blindGuideEnabled) PhantomColors.SpectralMint else PhantomColors.MutedAsh,
                modifier = Modifier
                    .semantics { contentDescription = "Toggle Eyes-Free Obstacle Haptic Cane" }
                    .clickable { onToggleBlindGuide() }
                    .padding(horizontal = 3.dp, vertical = 4.dp),
            )
            Text(
                text = if (showCornerHud) "[ HUD:ON ]" else "[ HUD:OFF ]",
                fontFamily = FontFamily.Monospace,
                fontSize = 9.5.sp,
                letterSpacing = 0.9.sp,
                color = if (showCornerHud) PhantomColors.GhostAmber else PhantomColors.MutedAsh,
                modifier = Modifier
                    .semantics { contentDescription = "Toggle Corner HUD" }
                    .clickable { onToggleHud() }
                    .padding(horizontal = 3.dp, vertical = 4.dp),
            )
        }

        Spacer(modifier = Modifier.height(8.dp))

        // Live Real-Time 0.35m..10.0m Ultrasonic SNR Echo Oscilloscope (Cyan = Walls, Amber = Complex-MTI Movers)
        EchoOscilloscopeStrip(
            rangeProfile64 = slam.rangeProfile64,
            mtiProfile64 = slam.mtiProfile64,
            nearestBounceM = slam.nearestBounceM,
            peakSnrDb = slam.peakSnrDb,
            sonarLocked = slam.sonarLocked,
        )

        Spacer(modifier = Modifier.height(8.dp))

        TelemetryRow(
            left = "ULTRA",
            leftVal = "18.4-22.8kHz | ${if (slam.sonarLocked) "LOCK" else "SCAN"} | ${if (slam.sonarStereo) "STEREO" else "MONO"} #${slam.sonarPulsesTotal}",
            right = "FPS",
            rightVal = "$fps",
        )
        TelemetryRow(
            left = "HOUSE",
            leftVal = "${slam.mappedVoxelCount} vox | ${slam.wallQuads3d.size}W ${slam.furnitureVoxelCount}F ${slam.doorways3d.size}D | ${"%.1f".format(slam.mappedAreaSqM)} m²",
            right = "BOUNCE",
            rightVal = if (slam.nearestBounceM > 0f) "${"%.2f".format(slam.nearestBounceM)}m" else "--",
        )
        TelemetryRow(
            left = "LIFE",
            leftVal = "${slam.dynamicClusters.size}/5 live | SEISMIC:${slam.seismicSurfaceMode} | STEPS:${slam.stepCount}",
            right = "SENSORS",
            rightVal = "${slam.activeSensorsCount} ON",
        )
        // Numbered Motion Log: every confirmed unique movement keeps its number + traced path length
        Text(
            text = "MOTION LOG \u00b7 ${slam.totalMotions} unique",
            fontFamily = FontFamily.Monospace,
            fontSize = 9.5.sp,
            letterSpacing = 1.2.sp,
            color = PhantomColors.GhostAmber,
            modifier = Modifier.padding(top = 4.dp, bottom = 2.dp),
        )
        if (slam.motionLog.isEmpty()) {
            Text(
                text = "  no confirmed movement yet (needs >= 4 echoes over 0.8 s while phone is steady)",
                fontFamily = FontFamily.Monospace,
                fontSize = 8.8.sp,
                color = PhantomColors.MutedAsh,
            )
        } else {
            for (m in slam.motionLog.take(5)) {
                val durS = ((m.lastSeenMs - m.firstSeenMs) / 1000f).coerceAtLeast(0f)
                Text(
                    text = "  M#${m.motionNo} ${if (m.active) "LIVE" else "gone"} \u00b7 ${m.moverClass.tag} \u00b7 ${"%.1f".format(durS)}s \u00b7 ${"%.1f".format(m.pathLenM)}m \u00b7 max ${"%.2f".format(m.peakSpeedMps)}m/s",
                    fontFamily = FontFamily.Monospace,
                    fontSize = 8.8.sp,
                    color = if (m.active) PhantomColors.PhosphorCyan else PhantomColors.MutedAsh,
                )
            }
        }
        TelemetryRow(
            left = "RF",
            leftVal = "WIFI:${t.wifiCount}(${t.wifiBestDbm}dBm) ${t.cellRat}:${t.cellCount} BLE:${t.bleCount}",
            right = "MAG",
            rightVal = "${"%.1f".format(t.magDeltaUt)} uT",
        )
        TelemetryRow(
            left = "ENV",
            leftVal = "LUX:${"%.0f".format(slam.lightLux)} ALT:${"%.1f".format(slam.baroAltDeltaM)}m CAP:${if (slam.capSenseNear) "NEAR" else "OK"}",
            right = "AMB",
            rightVal = "${slam.ambientDb.toInt()} dB",
        )

        Spacer(modifier = Modifier.height(8.dp))

        Box(
            modifier = Modifier
                .align(Alignment.CenterHorizontally)
                .width(42.dp)
                .height(3.5.dp)
                .clip(RoundedCornerShape(2.dp))
                .background(PhantomColors.MutedAsh.copy(alpha = 0.5f))
                .semantics { contentDescription = "Close Telemetry Drawer" }
                .clickable { onHide() },
        )
    }
}

/** Real-time 0.35m .. 10.0m Bandpass-Gated Ultrasonic Matched-Filter Echo Oscilloscope Strip. */
@Composable
private fun EchoOscilloscopeStrip(
    rangeProfile64: FloatArray,
    mtiProfile64: FloatArray,
    nearestBounceM: Float,
    peakSnrDb: Float,
    sonarLocked: Boolean,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(10.dp))
            .background(Color(0xFF070B12))
            .border(0.8.dp, PhantomColors.DimLine, RoundedCornerShape(10.dp))
            .padding(horizontal = 10.dp, vertical = 6.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                text = "ULTRASONIC ECHO (0.35m – 10m)",
                fontFamily = FontFamily.Monospace,
                fontSize = 8.5.sp,
                letterSpacing = 1.2.sp,
                color = PhantomColors.MutedAsh,
            )
            Text(
                text = if (sonarLocked && nearestBounceM > 0f) {
                    "${"%.2f".format(nearestBounceM)}m (+${"%.0f".format(peakSnrDb)}dB)"
                } else if (sonarLocked) {
                    "FLOOR +${"%.0f".format(peakSnrDb)}dB"
                } else "LISTENING",
                fontFamily = FontFamily.Monospace,
                fontSize = 8.5.sp,
                color = if (sonarLocked) PhantomColors.PhosphorCyan else PhantomColors.MutedAsh,
            )
        }
        Spacer(modifier = Modifier.height(4.dp))
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(44.dp),
        ) {
            val w = size.width
            val h = size.height
            // 2m, 4m, 6m, 8m vertical grid ticks
            for (g in 1..4) {
                val gx = w * (g / 5f)
                drawLine(Color(0x2800E5FF), Offset(gx, 0f), Offset(gx, h), 1f)
            }
            if (rangeProfile64.size >= 2) {
                val staticPath = Path()
                val mtiPath = Path()
                val stepX = w / (rangeProfile64.size - 1)
                for (i in rangeProfile64.indices) {
                    val x = i * stepX
                    val yStat = h - (rangeProfile64[i].coerceIn(0f, 1f) * (h - 4f)) - 2f
                    val yMti = h - (mtiProfile64[i].coerceIn(0f, 1f) * (h - 4f)) - 2f
                    if (i == 0) {
                        staticPath.moveTo(x, yStat)
                        mtiPath.moveTo(x, yMti)
                    } else {
                        staticPath.lineTo(x, yStat)
                        mtiPath.lineTo(x, yMti)
                    }
                }
                drawPath(staticPath, color = PhantomColors.PhosphorCyan, style = Stroke(width = 1.6.dp.toPx()))
                drawPath(mtiPath, color = PhantomColors.GhostAmber.copy(alpha = 0.85f), style = Stroke(width = 1.2.dp.toPx()))
            }
        }
    }
}

@Composable
private fun TelemetryRow(
    left: String,
    leftVal: String,
    right: String,
    rightVal: String,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 2.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(
            text = "$left: $leftVal",
            fontFamily = FontFamily.Monospace,
            fontSize = 9.8.sp,
            color = PhantomColors.SpectralWhite.copy(alpha = 0.88f),
        )
        Text(
            text = "$right $rightVal",
            fontFamily = FontFamily.Monospace,
            fontSize = 9.8.sp,
            color = PhantomColors.PhosphorCyan.copy(alpha = 0.9f),
        )
    }
}
