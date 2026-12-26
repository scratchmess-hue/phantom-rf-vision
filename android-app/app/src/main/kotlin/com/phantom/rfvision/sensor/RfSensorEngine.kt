package com.phantom.rfvision.sensor

import android.Manifest
import android.annotation.SuppressLint
import android.bluetooth.BluetoothManager
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.net.wifi.WifiManager
import android.net.wifi.rtt.RangingRequest
import android.net.wifi.rtt.RangingResult
import android.net.wifi.rtt.RangingResultCallback
import android.net.wifi.rtt.WifiRttManager
import android.os.Build
import android.telephony.CellInfo
import android.telephony.CellInfoLte
import android.telephony.CellInfoNr
import android.telephony.CellInfoWcdma
import android.telephony.CellSignalStrengthNr
import android.telephony.TelephonyManager
import androidx.core.content.ContextCompat
import com.phantom.rfvision.dsp.ImuMotionSample
import com.phantom.rfvision.dsp.RfEmitterSample
import com.phantom.rfvision.dsp.RfModality
import com.phantom.rfvision.dsp.SensorBatch
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Unrooted Multi-Modal Android RF + 3D Environmental Sensor Engine (v2.0).
 *
 * Fuses every stock-Android radio & physical field sensor without root:
 * 1. **Wi-Fi Sensing:** `WifiRttManager` (802.11mc/az FTM sub-meter ranging) + high-rate
 *    `WifiManager` link RSSI/Tx-Rx Mbps polling (10 Hz) + multi-BSSID scan sampling.
 * 2. **Cellular Sensing (5G NR / LTE / WCDMA):** `TelephonyManager.requestCellInfoUpdate`
 *    capturing RSRP, RSRQ, RSSI, SINR, and Timing Advance from serving + neighbor towers (~1.2 Hz).
 * 3. **Short-Range RF:** `BluetoothLeScanner` (`SCAN_MODE_LOW_LATENCY`, aggressive match) ambient BLE
 *    RSSI perturbation field + UWB hardware capability probe.
 * 4. **3D IMU Visor + World-Frame Magnetometer + Near-Field Proximity:**
 *    - `TYPE_ROTATION_VECTOR` / `TYPE_GAME_ROTATION_VECTOR` -> smooth 3D camera yaw/pitch/roll.
 *    - `TYPE_LINEAR_ACCELERATION` + `TYPE_GYROSCOPE` -> hand-shake clutter cancellation.
 *    - `TYPE_MAGNETIC_FIELD` transformed into world coordinates via rotation matrix `R * B_dev`
 *      so rotating the phone never spoofs anomalies, while real nearby structural metal / carried
 *      devices produce clean 3D magnetic gradient deltas (`uT`).
 *    - `TYPE_PROXIMITY` -> near-field occlusion detection (< 5 cm).
 * 5. **Optional USB-OTG Boost:** `UsbOtgRfDriver` auto-upgrades to ESP32 CSI / RTL-SDR.
 */
class RfSensorEngine(private val context: Context) : SensorEventListener {

    private val wifiManager =
        context.applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
    private val wifiRttManager: WifiRttManager? =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            context.applicationContext.getSystemService(Context.WIFI_RTT_RANGING_SERVICE) as? WifiRttManager
        } else {
            null
        }
    private val telephonyManager =
        context.applicationContext.getSystemService(Context.TELEPHONY_SERVICE) as? TelephonyManager
    private val bluetoothManager =
        context.applicationContext.getSystemService(Context.BLUETOOTH_SERVICE) as? BluetoothManager
    private val sensorManager =
        context.applicationContext.getSystemService(Context.SENSOR_SERVICE) as? SensorManager

    val usbOtgDriver = UsbOtgRfDriver(context.applicationContext)

    private val bgExecutor = Executors.newSingleThreadExecutor()

    private val latestWifiSamples = ConcurrentHashMap<Int, RfEmitterSample>()
    private val latestCellSamples = ConcurrentHashMap<Int, RfEmitterSample>()
    private val latestBleSamples = ConcurrentHashMap<Int, RfEmitterSample>()
    private val rttRangeByHash = ConcurrentHashMap<Int, Float>()

    @Volatile private var linAccelMag = 0f
    @Volatile private var gyroMag = 0f
    @Volatile private var yawRad = 0f
    @Volatile private var pitchRad = 0f
    @Volatile private var rollRad = 0f
    @Volatile private var wifiRttActiveCount = 0

    // IMU step-driven indoor odometry (tracks user walking through house without GPS/camera)
    @Volatile var phoneWorldX = 0f
        private set
    @Volatile var phoneWorldY = 0f
        private set
    @Volatile var stepCount = 0
        private set
    private var odometryZeroYaw = 0f
    private var odometryZeroed = false
    private var lastStepMs = 0L
    private var accelVerticalPrev = 0f

    // Vibro-seismic high-pass surface resonance & floor footstep/paw vibration monitor
    @Volatile var seismicVibration = 0f
        private set
    @Volatile var seismicSurfaceMode = "HANDHELD"
        private set
    private var accelHpPrevX = 0f
    private var accelHpPrevY = 0f
    private var accelHpPrevZ = 0f
    private var vibroProbeWindowEndMs = 0L
    private var vibroProbePeakEnergy = 0f

    // World-frame magnetometer tracking (rotation-compensated micro-Tesla gradient)
    private val rotMatrix = FloatArray(9).apply { this[0] = 1f; this[4] = 1f; this[8] = 1f }
    private var magWorldEmaX = 0f
    private var magWorldEmaY = 0f
    private var magWorldEmaZ = 0f
    private var magInitialized = false
    @Volatile private var magDeltaUt = 0f
    @Volatile private var magTotalUt = 0f
    @Volatile private var proximityNear = false
    private var proxMaxRange = 5f

    // Universal device environmental sensors (Barometer, Photodiode Light Shadow, Hardware Step, OEM CapSense/SAR)
    @Volatile private var lightLux = 0f
    @Volatile private var lightEma = 0f
    @Volatile private var lightShadowDelta = 0f
    private var lightInit = false
    @Volatile private var baroBaselineHpa = 0f
    @Volatile private var baroAltitudeDeltaM = 0f
    @Volatile private var capSenseNear = false
    @Volatile var activeHardwareSensorsCount = 0
        private set
    private val registeredSensors = ArrayList<Sensor>()

    private val hasWifiRttFeature: Boolean =
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.P &&
            context.packageManager.hasSystemFeature(PackageManager.FEATURE_WIFI_RTT)
    private val hasUwbFeature: Boolean =
        context.packageManager.hasSystemFeature("android.hardware.uwb")

    private var pollJob: Job? = null
    private var wifiReceiverRegistered = false
    private var bleScanning = false

    private val wifiScanReceiver = object : BroadcastReceiver() {
        override fun onReceive(ctx: Context, intent: Intent) {
            if (intent.action == WifiManager.SCAN_RESULTS_AVAILABLE_ACTION) {
                ingestWifiScanResults()
            }
        }
    }

    private val bleScanCallback = object : ScanCallback() {
        override fun onScanResult(callbackType: Int, result: ScanResult) {
            val addr = result.device?.address ?: return
            val hash = ("ble:$addr").hashCode()
            val rssi = result.rssi.toFloat()
            if (rssi > -115f && rssi < -10f) {
                latestBleSamples[hash] = RfEmitterSample(
                    emitterHash = hash,
                    modality = RfModality.BLE,
                    rssiDbm = rssi,
                    frequencyMhz = 2440,
                    snrDb = (rssi + 102f).coerceAtLeast(0f),
                    timestampMs = System.currentTimeMillis(),
                )
            }
        }

        override fun onBatchScanResults(results: MutableList<ScanResult>) {
            results.forEach { onScanResult(ScanSettings.CALLBACK_TYPE_ALL_MATCHES, it) }
        }
    }

    /** Zero-GC 200 Hz IMU callback for Acoustic SAR freehand back-projection. */
    @Volatile var onImu200Hz: ((Long, Float, Float, Float, Float, FloatArray) -> Unit)? = null

    fun start(scope: CoroutineScope) {
        stop()
        registerImuSensors()
        usbOtgDriver.start(scope)
        registerWifiScanReceiver()
        startBleScannerSafely()

        pollJob = scope.launch(Dispatchers.Default) {
            var tick = 0L
            while (isActive) {
                // High-rate Wi-Fi link RSSI + linkSpeed poll (10 Hz)
                pollWifiConnectionInfo()

                // Cellular + Wi-Fi multi-AP scan refresh (~1.25 Hz)
                if (tick % 8L == 0L) {
                    ingestWifiScanResults()
                    pollCellularInfo()
                }

                // Active Wi-Fi RTT 802.11mc ranging (~1 Hz when supported)
                if (tick % 10L == 0L && hasWifiRttFeature) {
                    triggerWifiRttRanging()
                }

                // Respectful Wi-Fi active scan trigger every 15s (respects Android throttle)
                if (tick % 150L == 0L) {
                    triggerWifiScanSafely()
                }

                // Retry BLE scanner if Bluetooth was turned on mid-session
                if (tick % 40L == 0L && !bleScanning) {
                    startBleScannerSafely()
                }

                if (tick % 40L == 0L) {
                    val cutoff = System.currentTimeMillis() - 14_000L
                    latestBleSamples.entries.removeIf { it.value.timestampMs < cutoff }
                }

                tick++
                delay(100L)
            }
        }
    }

    fun stop() {
        pollJob?.cancel()
        pollJob = null
        unregisterImuSensors()
        stopBleScannerSafely()
        usbOtgDriver.stop()
        if (wifiReceiverRegistered) {
            try {
                context.unregisterReceiver(wifiScanReceiver)
            } catch (_: Throwable) {
            }
            wifiReceiverRegistered = false
        }
    }

    fun rezeroMagneticBaseline() {
        magInitialized = false
        magDeltaUt = 0f
        phoneWorldX = 0f
        phoneWorldY = 0f
        stepCount = 0
        odometryZeroed = false
        baroBaselineHpa = 0f
        baroAltitudeDeltaM = 0f
        lightInit = false
        lightShadowDelta = 0f
    }

    /** Called immediately when a 35 ms haptic vibro-seismic chirp fires to measure surface coupling. */
    fun markVibroSeismicProbe(nowMs: Long = System.currentTimeMillis()) {
        vibroProbeWindowEndMs = nowMs + 180L
        vibroProbePeakEnergy = 0f
    }

    fun snapshotBatch(): SensorBatch {
        val now = System.currentTimeMillis()
        val combined = ArrayList<RfEmitterSample>(
            latestWifiSamples.size + latestCellSamples.size + latestBleSamples.size + 1
        )
        combined.addAll(latestWifiSamples.values)
        combined.addAll(latestCellSamples.values)
        combined.addAll(latestBleSamples.values)
        usbOtgDriver.getSyntheticEmitterSample()?.let { combined.add(it) }

        return SensorBatch(
            emitters = combined,
            imu = ImuMotionSample(
                linearAccelMag = linAccelMag,
                gyroMag = gyroMag,
                yawRad = yawRad,
                pitchRad = pitchRad,
                rollRad = rollRad,
                magDeltaUt = magDeltaUt,
                magTotalUt = magTotalUt,
                proximityNear = proximityNear,
                lightLux = lightLux,
                lightShadowDelta = lightShadowDelta,
                baroAltitudeDeltaM = baroAltitudeDeltaM,
                capSenseNear = capSenseNear,
                activeHardwareSensorsCount = activeHardwareSensorsCount,
            ),
            wifiRttSupported = hasWifiRttFeature,
            wifiRttActiveCount = wifiRttActiveCount,
            uwbSupported = hasUwbFeature,
            usbOtgMode = usbOtgDriver.activeMode.label,
            usbCsiMatrix = usbOtgDriver.getLiveMatrix(),
            timestampMs = now,
        )
    }

    private fun hasPerm(permission: String): Boolean {
        return ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED
    }

    private fun canReadWifiScans(): Boolean {
        val locOk = hasPerm(Manifest.permission.ACCESS_FINE_LOCATION) ||
            hasPerm(Manifest.permission.ACCESS_COARSE_LOCATION)
        val nearbyOk = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            hasPerm(Manifest.permission.NEARBY_WIFI_DEVICES)
        } else {
            true
        }
        return hasPerm(Manifest.permission.ACCESS_WIFI_STATE) && (locOk || nearbyOk)
    }

    private fun registerWifiScanReceiver() {
        if (wifiReceiverRegistered) return
        try {
            val filter = IntentFilter(WifiManager.SCAN_RESULTS_AVAILABLE_ACTION)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                context.registerReceiver(wifiScanReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
            } else {
                @Suppress("DEPRECATION")
                context.registerReceiver(wifiScanReceiver, filter)
            }
            wifiReceiverRegistered = true
        } catch (_: Throwable) {
        }
    }

    @Suppress("DEPRECATION")
    private fun pollWifiConnectionInfo() {
        val wm = wifiManager ?: return
        if (!hasPerm(Manifest.permission.ACCESS_WIFI_STATE)) return
        try {
            val info = wm.connectionInfo ?: return
            val rssi = info.rssi
            if (rssi > -115 && rssi < 0) {
                val bssidKey = info.bssid?.takeIf { it.isNotBlank() } ?: "wifi-serving-link"
                val hash = ("wifi:$bssidKey").hashCode()
                val freq = info.frequency.takeIf { it > 0 } ?: 5180
                // Blend subtle link-rate modulation into effective SNR for sub-dB link sensitivity
                val speedBonus = (info.linkSpeed.coerceIn(0, 1200) / 120f)
                latestWifiSamples[hash] = RfEmitterSample(
                    emitterHash = hash,
                    modality = RfModality.WIFI,
                    rssiDbm = rssi.toFloat(),
                    frequencyMhz = freq,
                    snrDb = (rssi + 96f + speedBonus * 0.25f).coerceAtLeast(0f),
                    qualityMetric = info.linkSpeed.toFloat(),
                    rangeMeters = rttRangeByHash[hash],
                    timestampMs = System.currentTimeMillis(),
                )
            }
        } catch (_: Throwable) {
        }
    }

    @SuppressLint("MissingPermission")
    private fun ingestWifiScanResults() {
        val wm = wifiManager ?: return
        if (!canReadWifiScans()) return
        try {
            val results = wm.scanResults ?: return
            val now = System.currentTimeMillis()
            for (sr in results.take(20)) {
                val bssid = sr.BSSID ?: continue
                if (sr.level <= -115 || sr.level >= 0) continue
                val hash = ("wifi:$bssid").hashCode()
                latestWifiSamples[hash] = RfEmitterSample(
                    emitterHash = hash,
                    modality = RfModality.WIFI,
                    rssiDbm = sr.level.toFloat(),
                    frequencyMhz = sr.frequency,
                    snrDb = (sr.level + 96f).coerceAtLeast(0f),
                    qualityMetric = sr.channelWidth.toFloat(),
                    rangeMeters = rttRangeByHash[hash],
                    timestampMs = now,
                )
            }
        } catch (_: Throwable) {
        }
    }

    @Suppress("DEPRECATION")
    private fun triggerWifiScanSafely() {
        val wm = wifiManager ?: return
        if (!canReadWifiScans() || !hasPerm(Manifest.permission.CHANGE_WIFI_STATE)) return
        try {
            wm.startScan()
        } catch (_: Throwable) {
        }
    }

    @SuppressLint("MissingPermission")
    private fun triggerWifiRttRanging() {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) return
        val rtt = wifiRttManager ?: return
        val wm = wifiManager ?: return
        if (!canReadWifiScans() || !rtt.isAvailable) return
        try {
            val candidates = wm.scanResults
                ?.filter { it.is80211mcResponder }
                ?.take(RangingRequest.getMaxPeers())
                .orEmpty()
            if (candidates.isEmpty()) {
                wifiRttActiveCount = 0
                return
            }
            val req = RangingRequest.Builder().addAccessPoints(candidates).build()
            rtt.startRanging(req, bgExecutor, object : RangingResultCallback() {
                override fun onRangingFailure(code: Int) {
                    wifiRttActiveCount = 0
                }

                override fun onRangingResults(results: MutableList<RangingResult>) {
                    var okCount = 0
                    val now = System.currentTimeMillis()
                    for (rr in results) {
                        if (rr.status == RangingResult.STATUS_SUCCESS) {
                            okCount++
                            val mac = rr.macAddress?.toString() ?: continue
                            val hash = ("wifi:$mac").hashCode()
                            val distM = (rr.distanceMm / 1000f).coerceIn(0.2f, 35f)
                            rttRangeByHash[hash] = distM
                            latestWifiSamples[hash] = RfEmitterSample(
                                emitterHash = hash,
                                modality = RfModality.WIFI,
                                rssiDbm = rr.rssi.toFloat(),
                                frequencyMhz = 5200,
                                snrDb = (rr.rssi + 96f).coerceAtLeast(0f),
                                rangeMeters = distM,
                                timestampMs = now,
                            )
                        }
                    }
                    wifiRttActiveCount = okCount
                }
            })
        } catch (_: Throwable) {
            wifiRttActiveCount = 0
        }
    }

    @SuppressLint("MissingPermission")
    private fun pollCellularInfo() {
        val tm = telephonyManager ?: return
        val fineLoc = hasPerm(Manifest.permission.ACCESS_FINE_LOCATION)
        val phoneOk = hasPerm(Manifest.permission.READ_PHONE_STATE)
        if (!fineLoc && !phoneOk) return

        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                tm.requestCellInfoUpdate(bgExecutor, object : TelephonyManager.CellInfoCallback() {
                    override fun onCellInfo(cellInfo: MutableList<CellInfo>) {
                        ingestCellList(cellInfo)
                    }

                    override fun onError(errorCode: Int, detail: Throwable?) {
                        try {
                            tm.allCellInfo?.let { ingestCellList(it) }
                        } catch (_: Throwable) {
                        }
                    }
                })
            } else {
                @Suppress("DEPRECATION")
                tm.allCellInfo?.let { ingestCellList(it) }
            }
        } catch (_: Throwable) {
        }
    }

    private fun ingestCellList(cells: List<CellInfo>) {
        val now = System.currentTimeMillis()
        for (ci in cells.take(12)) {
            when {
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && ci is CellInfoNr -> {
                    val ss = ci.cellSignalStrength as? CellSignalStrengthNr ?: continue
                    val rsrp = ss.ssRsrp.takeIf { it in -140..-35 } ?: ss.dbm
                    if (rsrp !in -140..-35) continue
                    val rsrq = ss.ssRsrq.takeIf { it in -35..5 }?.toFloat() ?: -12f
                    val sinr = ss.ssSinr.takeIf { it in -25..45 }?.toFloat() ?: 0f
                    val key = ("nr:${ci.cellIdentity.hashCode()}").hashCode()
                    latestCellSamples[key] = RfEmitterSample(
                        emitterHash = key,
                        modality = RfModality.CELL_5G_NR,
                        rssiDbm = rsrp.toFloat(),
                        frequencyMhz = 3500,
                        snrDb = sinr,
                        qualityMetric = rsrq + sinr * 0.5f,
                        timestampMs = now,
                    )
                }
                ci is CellInfoLte -> {
                    val ss = ci.cellSignalStrength
                    val rsrp = ss.rsrp.takeIf { it in -140..-35 } ?: ss.dbm
                    if (rsrp !in -140..-35) continue
                    val rsrq = ss.rsrq.takeIf { it in -35..5 }?.toFloat() ?: -12f
                    val sinr = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                        ss.rssnr.takeIf { it in -25..40 }?.toFloat() ?: 0f
                    } else 0f
                    val ta = ss.timingAdvance.takeIf { it in 0..1282 }
                    val taRange = ta?.let { (2.6f + (it * 0.55f)).coerceIn(2.6f, 9.2f) }
                    val key = ("lte:${ci.cellIdentity.pci}:${ci.cellIdentity.earfcn}").hashCode()
                    latestCellSamples[key] = RfEmitterSample(
                        emitterHash = key,
                        modality = RfModality.CELL_LTE,
                        rssiDbm = rsrp.toFloat(),
                        frequencyMhz = 2100,
                        snrDb = sinr,
                        qualityMetric = rsrq + sinr * 0.5f,
                        rangeMeters = taRange,
                        timestampMs = now,
                    )
                }
                ci is CellInfoWcdma -> {
                    val ss = ci.cellSignalStrength
                    val dbm = ss.dbm
                    if (dbm !in -140..-35) continue
                    val key = ("wcdma:${ci.cellIdentity.psc}").hashCode()
                    latestCellSamples[key] = RfEmitterSample(
                        emitterHash = key,
                        modality = RfModality.CELL_WCDMA,
                        rssiDbm = dbm.toFloat(),
                        frequencyMhz = 2100,
                        timestampMs = now,
                    )
                }
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun startBleScannerSafely() {
        if (bleScanning) return
        val btScanOk = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            hasPerm(Manifest.permission.BLUETOOTH_SCAN)
        } else {
            hasPerm(Manifest.permission.ACCESS_FINE_LOCATION)
        }
        if (!btScanOk) return
        try {
            val adapter = bluetoothManager?.adapter ?: return
            if (!adapter.isEnabled) return
            val scanner = adapter.bluetoothLeScanner ?: return
            val settings = ScanSettings.Builder()
                .setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY)
                .setMatchMode(ScanSettings.MATCH_MODE_AGGRESSIVE)
                .setCallbackType(ScanSettings.CALLBACK_TYPE_ALL_MATCHES)
                .build()
            scanner.startScan(null, settings, bleScanCallback)
            bleScanning = true
        } catch (_: Throwable) {
            bleScanning = false
        }
    }

    @SuppressLint("MissingPermission")
    private fun stopBleScannerSafely() {
        if (!bleScanning) return
        try {
            bluetoothManager?.adapter?.bluetoothLeScanner?.stopScan(bleScanCallback)
        } catch (_: Throwable) {
        }
        bleScanning = false
    }

    private fun registerImuSensors() {
        val sm = sensorManager ?: return
        registeredSensors.clear()

        fun bind(sensor: Sensor?, rate: Int) {
            if (sensor != null && registeredSensors.none { it == sensor }) {
                try {
                    if (sm.registerListener(this, sensor, rate)) {
                        registeredSensors.add(sensor)
                    }
                } catch (_: Throwable) {
                }
            }
        }

        // Core 6-DOF Motion, Orientation & Vibro-Seismic sensors
        bind(sm.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION), SensorManager.SENSOR_DELAY_FASTEST)
        bind(sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER), SensorManager.SENSOR_DELAY_FASTEST)
        bind(sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE), SensorManager.SENSOR_DELAY_GAME)
        bind(sm.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR) ?: sm.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR), SensorManager.SENSOR_DELAY_GAME)
        bind(sm.getDefaultSensor(Sensor.TYPE_GRAVITY), SensorManager.SENSOR_DELAY_GAME)

        // Magnetic, Barometric Altitude, Photodiode Shadow & Near-Field Proximity
        bind(sm.getDefaultSensor(Sensor.TYPE_MAGNETIC_FIELD), SensorManager.SENSOR_DELAY_GAME)
        bind(sm.getDefaultSensor(Sensor.TYPE_PRESSURE), SensorManager.SENSOR_DELAY_NORMAL)
        bind(sm.getDefaultSensor(Sensor.TYPE_LIGHT), SensorManager.SENSOR_DELAY_UI)
        val prox = sm.getDefaultSensor(Sensor.TYPE_PROXIMITY)
        if (prox != null) {
            proxMaxRange = prox.maximumRange.coerceAtLeast(1f)
            bind(prox, SensorManager.SENSOR_DELAY_UI)
        }
        bind(sm.getDefaultSensor(Sensor.TYPE_STEP_DETECTOR), SensorManager.SENSOR_DELAY_GAME)

        // Universal dynamic OEM SAR / Capacitive RF body-proximity sensor discovery (works on Motorola/Pixel/Samsung/etc.)
        try {
            val all = sm.getSensorList(Sensor.TYPE_ALL)
            for (s in all) {
                val st = (s.stringType ?: "").lowercase()
                val nm = (s.name ?: "").lowercase()
                if (st.contains("capsense") || st.contains("sar") || nm.contains("capsense")) {
                    bind(s, SensorManager.SENSOR_DELAY_UI)
                    if (registeredSensors.size >= 16) break
                }
            }
        } catch (_: Throwable) {
        }

        activeHardwareSensorsCount = registeredSensors.size
    }

    private fun unregisterImuSensors() {
        try {
            sensorManager?.unregisterListener(this)
        } catch (_: Throwable) {
        }
    }

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_LINEAR_ACCELERATION -> {
                val ax = event.values[0]; val ay = event.values[1]; val az = event.values[2]
                val m = sqrt(ax * ax + ay * ay + az * az)
                linAccelMag = 0.72f * linAccelMag + 0.28f * m
                onImu200Hz?.invoke(event.timestamp, ax, ay, az, gyroMag, rotMatrix)

                // Step-impulse odometry detector (0.65m per real walking step along compass heading)
                val now = System.currentTimeMillis()
                if (m > 1.75f && accelVerticalPrev <= 1.75f && gyroMag < 1.8f && (now - lastStepMs) > 380L) {
                    lastStepMs = now
                    stepCount++
                    if (!odometryZeroed) {
                        odometryZeroYaw = yawRad
                        odometryZeroed = true
                    }
                    val relYaw = yawRad - odometryZeroYaw
                    phoneWorldX = (phoneWorldX + kotlin.math.sin(relYaw) * 0.65f).coerceIn(-8.5f, 8.5f)
                    phoneWorldY = (phoneWorldY + kotlin.math.cos(relYaw) * 0.65f).coerceIn(-8.5f, 8.5f)
                }
                accelVerticalPrev = m
            }
            Sensor.TYPE_ACCELEROMETER -> {
                val ax = event.values[0]; val ay = event.values[1]; val az = event.values[2]
                // High-pass seismic jerk for floor footsteps / dog paws & vibro-impulse ring-down
                val dx = ax - accelHpPrevX; val dy = ay - accelHpPrevY; val dz = az - accelHpPrevZ
                accelHpPrevX = ax; accelHpPrevY = ay; accelHpPrevZ = az
                val jerk = sqrt(dx * dx + dy * dy + dz * dz)
                val now = System.currentTimeMillis()

                if (now < vibroProbeWindowEndMs) {
                    if (jerk > vibroProbePeakEnergy) vibroProbePeakEnergy = jerk
                    // Solid tables/floors show crisp low-damping micro-ringing when phone is flat/still
                    seismicSurfaceMode = if (gyroMag < 0.08f && vibroProbePeakEnergy > 0.35f) {
                        "SURFACE COUPLED"
                    } else {
                        "HANDHELD"
                    }
                } else if (gyroMag < 0.06f && linAccelMag < 0.15f) {
                    // Phone is stationary: monitor micro-seismic floor vibrations (footsteps / pet paws)
                    val normSeis = ((jerk - 0.06f) / 0.45f).coerceIn(0f, 1f)
                    seismicVibration = 0.80f * seismicVibration + 0.20f * normSeis
                } else {
                    seismicVibration *= 0.85f
                }
            }
            Sensor.TYPE_GYROSCOPE -> {
                val g = sqrt(event.values[0] * event.values[0] + event.values[1] * event.values[1] + event.values[2] * event.values[2])
                gyroMag = 0.72f * gyroMag + 0.28f * g
            }
            Sensor.TYPE_ROTATION_VECTOR, Sensor.TYPE_GAME_ROTATION_VECTOR -> {
                val orient = FloatArray(3)
                SensorManager.getRotationMatrixFromVector(rotMatrix, event.values)
                SensorManager.getOrientation(rotMatrix, orient)
                yawRad = orient[0]
                pitchRad = orient[1]
                rollRad = orient[2]
            }
            Sensor.TYPE_MAGNETIC_FIELD -> {
                // Transform B_device into world frame using rotMatrix so turning the phone cancels Earth's field rotation!
                val bx = event.values[0]
                val by = event.values[1]
                val bz = event.values[2]
                val wx = rotMatrix[0] * bx + rotMatrix[1] * by + rotMatrix[2] * bz
                val wy = rotMatrix[3] * bx + rotMatrix[4] * by + rotMatrix[5] * bz
                val wz = rotMatrix[6] * bx + rotMatrix[7] * by + rotMatrix[8] * bz
                magTotalUt = sqrt(wx * wx + wy * wy + wz * wz)

                if (!magInitialized) {
                    magWorldEmaX = wx; magWorldEmaY = wy; magWorldEmaZ = wz
                    magInitialized = true
                    magDeltaUt = 0f
                } else {
                    val dx = wx - magWorldEmaX
                    val dy = wy - magWorldEmaY
                    val dz = wz - magWorldEmaZ
                    val delta = sqrt(dx * dx + dy * dy + dz * dz)
                    magDeltaUt = 0.72f * magDeltaUt + 0.28f * delta
                    // Slow ambient drift adaptation
                    magWorldEmaX += 0.015f * dx
                    magWorldEmaY += 0.015f * dy
                    magWorldEmaZ += 0.015f * dz
                }
            }
            Sensor.TYPE_PROXIMITY -> {
                proximityNear = event.values[0] < (proxMaxRange * 0.75f)
            }
            Sensor.TYPE_LIGHT -> {
                val lux = event.values[0].coerceAtLeast(0f)
                lightLux = lux
                if (!lightInit) {
                    lightEma = lux
                    lightInit = true
                } else {
                    val relChange = abs(lux - lightEma) / max(lightEma + 2f, 2f)
                    lightShadowDelta = 0.65f * lightShadowDelta + 0.35f * relChange.coerceIn(0f, 1.5f)
                    lightEma += 0.04f * (lux - lightEma)
                }
            }
            Sensor.TYPE_PRESSURE -> {
                val hpa = event.values[0]
                if (hpa in 300f..1100f) {
                    if (baroBaselineHpa == 0f) baroBaselineHpa = hpa
                    // Barometric altitude difference (~8.4 meters per hPa near sea level)
                    val altDelta = 44330f * (1f - (hpa / baroBaselineHpa).toDouble().pow(1.0 / 5.255).toFloat())
                    baroAltitudeDeltaM = 0.85f * baroAltitudeDeltaM + 0.15f * altDelta.coerceIn(-6f, 12f)
                }
            }
            Sensor.TYPE_STEP_DETECTOR -> {
                val now = System.currentTimeMillis()
                if (now - lastStepMs > 300L) {
                    lastStepMs = now
                    stepCount++
                    if (!odometryZeroed) { odometryZeroYaw = yawRad; odometryZeroed = true }
                    val relYaw = yawRad - odometryZeroYaw
                    phoneWorldX = (phoneWorldX + kotlin.math.sin(relYaw) * 0.68f).coerceIn(-14.0f, 14.0f)
                    phoneWorldY = (phoneWorldY + kotlin.math.cos(relYaw) * 0.68f).coerceIn(-14.0f, 14.0f)
                }
            }
            else -> {
                val st = (event.sensor.stringType ?: "").lowercase()
                if (st.contains("capsense") || st.contains("sar")) {
                    capSenseNear = event.values.isNotEmpty() && event.values[0] > 0.5f
                }
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
