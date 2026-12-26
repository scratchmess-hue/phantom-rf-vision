package com.phantom.rfvision

import android.Manifest
import android.content.Intent
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.lifecycleScope
import com.phantom.rfvision.dsp.AcousticSarBackprojector
import com.phantom.rfvision.dsp.MimoUltrasonicEngine
import com.phantom.rfvision.dsp.PhantomFrame
import com.phantom.rfvision.dsp.Progressive3DSlamEngine
import com.phantom.rfvision.dsp.RfNeuralPrior
import com.phantom.rfvision.dsp.SensorBatch
import com.phantom.rfvision.dsp.SlamSceneState
import com.phantom.rfvision.dsp.TomographyMathEngine
import com.phantom.rfvision.dsp.Vec2
import com.phantom.rfvision.export.ExportResult
import com.phantom.rfvision.export.MediaExportManager
import com.phantom.rfvision.haptic.HapticEngine
import com.phantom.rfvision.render.DepthSurfelRenderer
import com.phantom.rfvision.render.GhostRenderer
import com.phantom.rfvision.render.SarVisorState
import com.phantom.rfvision.render.VisionMode
import com.phantom.rfvision.sensor.AcousticSonarEngine
import com.phantom.rfvision.sensor.RfSensorEngine
import com.phantom.rfvision.sensor.SonarPowerMode
import com.phantom.rfvision.ui.PhantomScreen
import com.phantom.rfvision.ui.PhantomTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File

/**
 * PHANTOM // VISIONLESS VISION v6.0 — Acoustic-SAR Camera-Like Depth Visor, 2x2 MIMO + CLEAN & Semantic 3D SLAM.
 */
class MainActivity : ComponentActivity() {

    private lateinit var sensorEngine: RfSensorEngine
    private lateinit var sonarEngine: AcousticSonarEngine
    private lateinit var mimoEngine: MimoUltrasonicEngine
    private lateinit var sarBackprojector: AcousticSarBackprojector
    private lateinit var depthRenderer: DepthSurfelRenderer
    private lateinit var neuralPrior: RfNeuralPrior
    private lateinit var mathEngine: TomographyMathEngine
    private lateinit var slamEngine: Progressive3DSlamEngine
    private lateinit var ghostRenderer: GhostRenderer
    private lateinit var exportManager: MediaExportManager
    private lateinit var hapticEngine: HapticEngine
    private lateinit var mapPersistFile: File

    private var hasAcceptedInvitation by mutableStateOf(false)
    private var visionMode by mutableStateOf(VisionMode.GHOST)
    private var isRecording by mutableStateOf(false)
    private var recordingSeconds by mutableIntStateOf(0)
    private var sonarPowerMode by mutableStateOf(SonarPowerMode.MAX)
    private var blindGuideEnabled by mutableStateOf(false)
    private var lastExport by mutableStateOf<ExportResult?>(null)
    private var shutterFlashTrigger by mutableIntStateOf(0)
    private var sweepTrigger by mutableIntStateOf(0)
    private var epochCommitTrigger by mutableIntStateOf(0)
    private var currentFrame by mutableStateOf<PhantomFrame?>(null)
    private var currentSlam by mutableStateOf(SlamSceneState())
    private var currentSarState by mutableStateOf(SarVisorState())

    private var dspLoopJob: Job? = null
    private var mimoLoopJob: Job? = null
    private var recTimerJob: Job? = null

    private val permissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { _ ->
        enterLiveSensingMode()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        configureObsidianEdgeToEdge()

        mapPersistFile = File(filesDir, "phantom_house_map_v4.bin")
        sensorEngine = RfSensorEngine(applicationContext)
        sonarEngine = AcousticSonarEngine(applicationContext)
        mimoEngine = MimoUltrasonicEngine(applicationContext)
        sarBackprojector = AcousticSarBackprojector()
        depthRenderer = DepthSurfelRenderer()
        sensorEngine.onImu200Hz = { ts, ax, ay, az, gyro, rot ->
            sarBackprojector.updateImu(ts, ax, ay, az, gyro, rot)
        }
        neuralPrior = RfNeuralPrior().apply {
            loadFromAssets(applicationContext, "rf_vision_weights.bin")
        }
        mathEngine = TomographyMathEngine(neuralPrior = neuralPrior)
        slamEngine = Progressive3DSlamEngine().apply {
            loadSparseMap(mapPersistFile)
        }
        ghostRenderer = GhostRenderer()
        exportManager = MediaExportManager(applicationContext)
        hapticEngine = HapticEngine(applicationContext)

        currentFrame = mathEngine.process(SensorBatch())
        sensorEngine.usbOtgDriver.handleIntentDevice(intent)

        setContent {
            PhantomTheme {
                val frame = currentFrame ?: mathEngine.process(SensorBatch())
                PhantomScreen(
                    hasAcceptedInvitation = hasAcceptedInvitation,
                    frame = frame,
                    slam = currentSlam,
                    sarState = currentSarState,
                    renderer = ghostRenderer,
                    mode = visionMode,
                    isRecording = isRecording,
                    recordingSeconds = recordingSeconds,
                    sonarPowerMode = sonarPowerMode,
                    blindGuideEnabled = blindGuideEnabled,
                    lastExport = lastExport,
                    shutterFlashTrigger = shutterFlashTrigger,
                    sweepTrigger = sweepTrigger,
                    epochCommitTrigger = epochCommitTrigger,
                    onAcceptInvitation = { requestPermissionsAndTune() },
                    onCycleMode = {
                        hapticEngine.pulseModeTick()
                        val modes = VisionMode.entries
                        val next = modes[(visionMode.ordinal + 1) % modes.size]
                        visionMode = next
                        syncAcousticBackendForMode(next)
                    },
                    onSnapPng = { captureLosslessSnapshot() },
                    onStartRecord = { beginVideoRecording() },
                    onStopRecord = { endVideoRecording() },
                    onRoomSweep = { triggerSonarReZero() },
                    onCycleSonarPower = {
                        val modes = SonarPowerMode.entries
                        sonarPowerMode = modes[(sonarPowerMode.ordinal + 1) % modes.size]
                        sonarEngine.powerMode = sonarPowerMode
                        mimoEngine.txGain = when (sonarPowerMode) {
                            SonarPowerMode.MAX -> 0.85f
                            SonarPowerMode.PET_SAFE -> 0.28f
                            SonarPowerMode.MUTE -> 0.0f
                        }
                        hapticEngine.pulseModeTick()
                    },
                    onToggleBlindGuide = {
                        blindGuideEnabled = !blindGuideEnabled
                        hapticEngine.pulseModeTick()
                    },
                    onShareExport = { exportManager.shareExport(it) },
                    onDismissExport = { lastExport = null },
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        sensorEngine.usbOtgDriver.handleIntentDevice(intent)
    }

    override fun onResume() {
        super.onResume()
        if (hasAcceptedInvitation) {
            startLivePipeline()
        }
    }

    override fun onPause() {
        super.onPause()
        if (isRecording) endVideoRecording()
        slamEngine.saveSparseMap(mapPersistFile)
        stopLivePipeline()
    }

    private fun configureObsidianEdgeToEdge() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        @Suppress("DEPRECATION")
        window.statusBarColor = Color.TRANSPARENT
        @Suppress("DEPRECATION")
        window.navigationBarColor = Color.TRANSPARENT
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.isAppearanceLightStatusBars = false
        controller.isAppearanceLightNavigationBars = false
    }

    private fun requestPermissionsAndTune() {
        hapticEngine.pulseModeTick()
        val perms = buildList {
            add(Manifest.permission.RECORD_AUDIO)
            add(Manifest.permission.ACCESS_FINE_LOCATION)
            add(Manifest.permission.ACCESS_COARSE_LOCATION)
            add(Manifest.permission.READ_PHONE_STATE)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                add(Manifest.permission.NEARBY_WIFI_DEVICES)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                add(Manifest.permission.BLUETOOTH_SCAN)
                add(Manifest.permission.BLUETOOTH_CONNECT)
            }
            if (Build.VERSION.SDK_INT <= Build.VERSION_CODES.P) {
                add(Manifest.permission.WRITE_EXTERNAL_STORAGE)
            }
        }.toTypedArray()

        try {
            permissionLauncher.launch(perms)
        } catch (_: Throwable) {
            enterLiveSensingMode()
        }
    }

    private fun enterLiveSensingMode() {
        hasAcceptedInvitation = true
        startLivePipeline()
    }

    private fun startLivePipeline() {
        if (dspLoopJob?.isActive == true) return
        sensorEngine.start(lifecycleScope)
        sonarEngine.powerMode = sonarPowerMode
        syncAcousticBackendForMode(visionMode)

        dspLoopJob = lifecycleScope.launch(Dispatchers.Default) {
            while (isActive) {
                val batch = sensorEngine.snapshotBatch()
                val nextRfFrame = mathEngine.process(batch)
                val sonarSnap = sonarEngine.latestSnapshot
                val nextSlam = slamEngine.update(
                    sonar = sonarSnap,
                    rfFrame = nextRfFrame,
                    imu = batch.imu,
                    phoneWorldXY = Vec2(sensorEngine.phoneWorldX, sensorEngine.phoneWorldY),
                    stepCount = sensorEngine.stepCount,
                    seismicVibration = sensorEngine.seismicVibration,
                    seismicSurfaceMode = sensorEngine.seismicSurfaceMode,
                    nowMs = batch.timestampMs,
                )

                currentFrame = nextRfFrame
                currentSlam = nextSlam

                // Every 4.0-second epoch commit: gentle vibro-seismic probe + visual expansion + offline save!
                if (nextSlam.justCommittedEpoch) {
                    epochCommitTrigger++
                    sensorEngine.markVibroSeismicProbe(batch.timestampMs)
                    hapticEngine.pulseVibroSeismicChirp()
                    if (nextSlam.epochIndex % 3 == 0) {
                        slamEngine.saveSparseMap(mapPersistFile)
                    }
                } else if (blindGuideEnabled && nextSlam.sonarLocked && nextSlam.nearestBounceM > 0.1f) {
                    hapticEngine.pulseObstacleGuide(nextSlam.nearestBounceM)
                } else if (nextSlam.dynamicClusters.isNotEmpty() && nextRfFrame.justLocked) {
                    hapticEngine.pulsePresenceHeartbeat()
                }

                delay(50L)
            }
        }
    }

    private fun syncAcousticBackendForMode(mode: VisionMode) {
        if (!hasAcceptedInvitation) return
        if (mode == VisionMode.LIDAR_VIEW) {
            sonarEngine.stop()
            if (mimoLoopJob?.isActive != true) {
                mimoLoopJob = lifecycleScope.launch(Dispatchers.Default) {
                    val started = mimoEngine.start()
                    while (isActive && visionMode == VisionMode.LIDAR_VIEW) {
                        if (started && mimoEngine.processFrame()) {
                            val panGated = !currentSlam.mtiStabilized
                            sarBackprojector.pushAndReconstruct(mimoEngine, isPanGated = panGated)
                            val bmp = depthRenderer.render(
                                depth = sarBackprojector.depthMap,
                                confidence = sarBackprojector.confidenceMap,
                                mti = sarBackprojector.mtiMap,
                                srcW = sarBackprojector.width,
                                srcH = sarBackprojector.height,
                                minRangeM = sarBackprojector.minRangeM,
                                maxRangeM = sarBackprojector.maxRangeM,
                            )
                            currentSarState = SarVisorState(
                                bitmap = bmp,
                                sampleRateHz = mimoEngine.sampleRateHz,
                                usedUnprocessed = mimoEngine.usedUnprocessedSource,
                                apertureCm = sarBackprojector.syntheticApertureCm,
                                dspMs = sarBackprojector.lastDspMs,
                                frameCount = sarBackprojector.frameCount,
                                isPanGated = panGated,
                                active = true,
                            )
                        } else {
                            delay(50L)
                        }
                    }
                    mimoEngine.stop()
                }
            }
        } else {
            mimoLoopJob?.cancel()
            mimoLoopJob = null
            mimoEngine.stop()
            sonarEngine.start(lifecycleScope)
        }
    }

    private fun stopLivePipeline() {
        dspLoopJob?.cancel()
        dspLoopJob = null
        mimoLoopJob?.cancel()
        mimoLoopJob = null
        mimoEngine.stop()
        sonarEngine.stop()
        sensorEngine.stop()
    }

    private fun triggerSonarReZero() {
        hapticEngine.pulseSonarSweep()
        sensorEngine.rezeroMagneticBaseline()
        sonarEngine.resetStaticAcousticBaseline()
        mimoEngine.resetCalibration()
        sarBackprojector.reset()
        mathEngine.triggerRoomSweep()
        slamEngine.clearMapAndRezero()
        try { mapPersistFile.delete() } catch (_: Throwable) {}
        sweepTrigger++
    }

    private fun captureLosslessSnapshot() {
        val snapFrame = currentFrame ?: return
        val snapSlam = currentSlam
        val snapSar = currentSarState
        hapticEngine.pulseShutterSnap()
        shutterFlashTrigger++
        lifecycleScope.launch {
            val saved = exportManager.captureLosslessPng(
                frame = snapFrame,
                slam = snapSlam,
                mode = visionMode,
                includeHud = false,
                sarState = snapSar,
            )
            if (saved != null) lastExport = saved
        }
    }

    private fun beginVideoRecording() {
        if (isRecording) return
        val started = exportManager.startVideoRecording(
            scope = lifecycleScope,
            frameProvider = { currentFrame ?: mathEngine.process(SensorBatch()) },
            slamProvider = { currentSlam },
            modeProvider = { visionMode },
            hudProvider = { false },
            sarProvider = { currentSarState },
            onCompleted = { result ->
                isRecording = false
                recTimerJob?.cancel()
                recordingSeconds = 0
                if (result != null) lastExport = result
            },
        )
        if (started) {
            isRecording = true
            recordingSeconds = 0
            hapticEngine.pulseRecordToggle(started = true)
            recTimerJob?.cancel()
            recTimerJob = lifecycleScope.launch {
                while (isActive && isRecording) {
                    delay(1000L)
                    recordingSeconds++
                }
            }
        }
    }

    private fun endVideoRecording() {
        if (!isRecording) return
        hapticEngine.pulseRecordToggle(started = false)
        recTimerJob?.cancel()
        exportManager.stopVideoRecording()
    }
}
