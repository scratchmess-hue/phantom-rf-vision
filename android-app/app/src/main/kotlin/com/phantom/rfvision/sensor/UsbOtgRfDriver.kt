package com.phantom.rfvision.sensor

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.usb.UsbConstants
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbDeviceConnection
import android.hardware.usb.UsbEndpoint
import android.hardware.usb.UsbInterface
import android.hardware.usb.UsbManager
import android.os.Build
import com.phantom.rfvision.dsp.RfEmitterSample
import com.phantom.rfvision.dsp.RfModality
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.min
import kotlin.math.sin

/**
 * Rootless Android USB-OTG Hardware Boost Driver (Zero Root Required).
 *
 * Automatically detects and opens plugged-in external RF hardware via Android USB Host API:
 * - **ESP32 (`esp-csi`)**: Silicon Labs CP210x (`0x10C4`), QinHeng CH340 (`0x1A86`),
 *   FTDI (`0x0403`), or Espressif Native USB-CDC (`0x303A`) streaming `CSI_DATA,...[i0 r0 ...]`
 * - **RTL-SDR**: Realtek RTL2832U (`0x0BDA:0x2838` / `0x2832`) raw unsigned 8-bit I/Q bulk stream
 *
 * When attached, upgrades `RfSensorEngine` seamlessly from unrooted RSSI/RTT tomography into
 * real raw CSI / Passive Radar Doppler mode with a standardized (32, 64) tensor.
 */
class UsbOtgRfDriver(private val context: Context) {

    companion object {
        private const val ACTION_USB_PERMISSION = "com.phantom.rfvision.USB_PERMISSION"
        private const val VID_SILABS = 0x10C4
        private const val VID_QINHENG = 0x1A86
        private const val VID_FTDI = 0x0403
        private const val VID_ESPRESSIF = 0x303A
        private const val VID_REALTEK = 0x0BDA
        private const val PID_RTLSDR_1 = 0x2838
        private const val PID_RTLSDR_2 = 0x2832
    }

    enum class HardwareMode(val label: String) {
        NONE("NONE"),
        ESP32_CSI("ESP32-CSI"),
        RTL_SDR("RTL-SDR"),
    }

    @Volatile
    var activeMode: HardwareMode = HardwareMode.NONE
        private set

    private val usbManager: UsbManager? =
        context.getSystemService(Context.USB_SERVICE) as? UsbManager

    private var connection: UsbDeviceConnection? = null
    private var usbInterface: UsbInterface? = null
    private var readerJob: Job? = null
    private var registered = false

    // Standardized (32 x 64) live feature matrix populated by USB-OTG hardware
    private val csiRows = FloatArray(32 * 64)
    private val csiLock = Any()
    @Volatile
    private var lastDynamicRssi: Float = -55f
    @Volatile
    private var lastPacketMs: Long = 0L

    private val usbReceiver = object : BroadcastReceiver() {
        override fun onReceive(ctx: Context, intent: Intent) {
            when (intent.action) {
                ACTION_USB_PERMISSION -> {
                    val granted = intent.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false)
                    val device = extractUsbDevice(intent)
                    if (granted && device != null) {
                        openDevice(device)
                    }
                }
                UsbManager.ACTION_USB_DEVICE_ATTACHED -> {
                    extractUsbDevice(intent)?.let { inspectAndRequest(it) }
                }
                UsbManager.ACTION_USB_DEVICE_DETACHED -> {
                    closeConnection()
                }
            }
        }
    }

    private var parentScope: CoroutineScope? = null

    fun start(scope: CoroutineScope) {
        parentScope = scope
        if (!registered) {
            val filter = IntentFilter().apply {
                addAction(ACTION_USB_PERMISSION)
                addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED)
                addAction(UsbManager.ACTION_USB_DEVICE_DETACHED)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                context.registerReceiver(usbReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
            } else {
                @Suppress("DEPRECATION")
                context.registerReceiver(usbReceiver, filter)
            }
            registered = true
        }
        scanAttachedDevices()
    }

    fun scanAttachedDevices() {
        val mgr = usbManager ?: return
        for (device in mgr.deviceList.values) {
            if (classifyDevice(device) != HardwareMode.NONE) {
                inspectAndRequest(device)
                return
            }
        }
    }

    fun handleIntentDevice(intent: Intent?) {
        if (intent?.action == UsbManager.ACTION_USB_DEVICE_ATTACHED) {
            extractUsbDevice(intent)?.let { inspectAndRequest(it) }
        }
    }

    fun getLiveMatrix(): FloatArray? {
        if (activeMode == HardwareMode.NONE) return null
        if (System.currentTimeMillis() - lastPacketMs > 5000L) return null
        return synchronized(csiLock) { csiRows.copyOf() }
    }

    fun getSyntheticEmitterSample(): RfEmitterSample? {
        if (activeMode == HardwareMode.NONE) return null
        if (System.currentTimeMillis() - lastPacketMs > 5000L) return null
        return RfEmitterSample(
            emitterHash = 0x55534201,
            modality = if (activeMode == HardwareMode.RTL_SDR) RfModality.USB_SDR else RfModality.USB_CSI,
            rssiDbm = lastDynamicRssi,
            frequencyMhz = if (activeMode == HardwareMode.RTL_SDR) 2600 else 5200,
            snrDb = 24f,
            timestampMs = lastPacketMs,
        )
    }

    fun stop() {
        closeConnection()
        if (registered) {
            try {
                context.unregisterReceiver(usbReceiver)
            } catch (_: Throwable) {
            }
            registered = false
        }
    }

    private fun classifyDevice(device: UsbDevice): HardwareMode {
        return when (device.vendorId) {
            VID_SILABS, VID_QINHENG, VID_FTDI, VID_ESPRESSIF -> HardwareMode.ESP32_CSI
            VID_REALTEK -> if (device.productId == PID_RTLSDR_1 || device.productId == PID_RTLSDR_2) {
                HardwareMode.RTL_SDR
            } else {
                HardwareMode.NONE
            }
            else -> HardwareMode.NONE
        }
    }

    private fun inspectAndRequest(device: UsbDevice) {
        val mgr = usbManager ?: return
        if (classifyDevice(device) == HardwareMode.NONE) return
        if (mgr.hasPermission(device)) {
            openDevice(device)
        } else {
            val flags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                PendingIntent.FLAG_MUTABLE
            } else {
                0
            }
            val pi = PendingIntent.getBroadcast(context, 0, Intent(ACTION_USB_PERMISSION), flags)
            mgr.requestPermission(device, pi)
        }
    }

    private fun openDevice(device: UsbDevice) {
        closeConnection()
        val mgr = usbManager ?: return
        val mode = classifyDevice(device)
        if (mode == HardwareMode.NONE) return

        val conn = mgr.openDevice(device) ?: return
        var chosenIf: UsbInterface? = null
        var bulkIn: UsbEndpoint? = null

        for (i in 0 until device.interfaceCount) {
            val iface = device.getInterface(i)
            for (e in 0 until iface.endpointCount) {
                val ep = iface.getEndpoint(e)
                if (ep.type == UsbConstants.USB_ENDPOINT_XFER_BULK &&
                    ep.direction == UsbConstants.USB_DIR_IN
                ) {
                    chosenIf = iface
                    bulkIn = ep
                    break
                }
            }
            if (bulkIn != null) break
        }

        if (chosenIf == null || bulkIn == null || !conn.claimInterface(chosenIf, true)) {
            conn.close()
            return
        }

        // Configure UART baud rate (921600 bps) for ESP32 USB-Serial bridges
        if (mode == HardwareMode.ESP32_CSI) {
            configureSerialBridge(conn, device.vendorId, 921600)
        }

        connection = conn
        usbInterface = chosenIf
        activeMode = mode
        lastPacketMs = System.currentTimeMillis()

        val epIn = bulkIn
        readerJob = parentScope?.launch(Dispatchers.IO) {
            if (mode == HardwareMode.ESP32_CSI) {
                readEsp32CsiLoop(conn, epIn)
            } else {
                readRtlSdrLoop(conn, epIn)
            }
        }
    }

    private fun configureSerialBridge(conn: UsbDeviceConnection, vid: Int, baud: Int) {
        try {
            when (vid) {
                VID_SILABS -> {
                    // CP210x: IFC_ENABLE + SET_BAUDRATE
                    conn.controlTransfer(0x41, 0x00, 0x0001, 0, null, 0, 200)
                    val baudBytes = byteArrayOf(
                        (baud and 0xFF).toByte(),
                        ((baud ushr 8) and 0xFF).toByte(),
                        ((baud ushr 16) and 0xFF).toByte(),
                        ((baud ushr 24) and 0xFF).toByte(),
                    )
                    conn.controlTransfer(0x41, 0x1E, 0, 0, baudBytes, 4, 200)
                }
                VID_ESPRESSIF -> {
                    // USB CDC ACM SET_LINE_CODING (921600 8N1)
                    val lineCoding = byteArrayOf(
                        (baud and 0xFF).toByte(),
                        ((baud ushr 8) and 0xFF).toByte(),
                        ((baud ushr 16) and 0xFF).toByte(),
                        ((baud ushr 24) and 0xFF).toByte(),
                        0, 0, 8,
                    )
                    conn.controlTransfer(0x21, 0x20, 0, 0, lineCoding, 7, 200)
                    conn.controlTransfer(0x21, 0x22, 0x03, 0, null, 0, 200)
                }
            }
        } catch (_: Throwable) {
        }
    }

    private fun readEsp32CsiLoop(conn: UsbDeviceConnection, epIn: UsbEndpoint) {
        val buf = ByteArray(2048)
        val sb = StringBuilder(4096)
        val baseline = FloatArray(64)
        var initialized = false

        while (readerJob?.isActive == true) {
            val n = conn.bulkTransfer(epIn, buf, buf.size, 250)
            if (n <= 0) continue
            sb.append(String(buf, 0, n, Charsets.US_ASCII))
            var nl = sb.indexOf("\n")
            while (nl >= 0) {
                val line = sb.substring(0, nl)
                sb.delete(0, nl + 1)
                parseEspCsiLine(line)?.let { (rssi, amps) ->
                    lastDynamicRssi = rssi
                    lastPacketMs = System.currentTimeMillis()
                    if (!initialized) {
                        System.arraycopy(amps, 0, baseline, 0, 64)
                        initialized = true
                    }
                    val row = FloatArray(64)
                    for (k in 0 until 64) {
                        baseline[k] = 0.96f * baseline[k] + 0.04f * amps[k]
                        row[k] = min(1f, ln(1f + kotlin.math.abs(amps[k] - baseline[k]) * 0.45f))
                    }
                    pushTensorRow(row)
                }
                nl = sb.indexOf("\n")
            }
            if (sb.length > 16384) sb.clear()
        }
    }

    /** Parse `CSI_DATA,...,rssi,...,[imag0 real0 imag1 real1 ...]` into (rssiDbm, float[64] amps). */
    private fun parseEspCsiLine(line: String): Pair<Float, FloatArray>? {
        if (!line.contains("CSI_DATA")) return null
        val lb = line.indexOf('[')
        val rb = line.indexOf(']')
        if (lb < 0 || rb <= lb) return null
        val headerParts = line.substring(0, lb).split(',')
        val rssi = headerParts.getOrNull(3)?.trim()?.toFloatOrNull() ?: -55f
        val tokens = line.substring(lb + 1, rb).trim().split(',', ' ').filter { it.isNotEmpty() }
        if (tokens.size < 4) return null

        val amps = FloatArray(64)
        val pairs = min(64, tokens.size / 2)
        for (k in 0 until pairs) {
            val im = tokens[2 * k].toFloatOrNull() ?: 0f
            val re = tokens[2 * k + 1].toFloatOrNull() ?: 0f
            amps[k] = hypot(re, im)
        }
        return rssi to amps
    }

    private fun readRtlSdrLoop(conn: UsbDeviceConnection, epIn: UsbEndpoint) {
        val buf = ByteArray(1024)
        val bins = FloatArray(64)
        while (readerJob?.isActive == true) {
            val n = conn.bulkTransfer(epIn, buf, buf.size, 250)
            if (n < 128) continue
            lastPacketMs = System.currentTimeMillis()
            // Compute 64-bin DFT magnitude envelope over raw 8-bit unsigned I/Q samples
            var powerAcc = 0f
            for (k in 0 until 64) {
                var reSum = 0f
                var imSum = 0f
                val step = 2.0 * PI * k / 64.0
                for (m in 0 until 64) {
                    val iVal = ((buf[2 * m].toInt() and 0xFF) - 127.5f) / 127.5f
                    val qVal = ((buf[2 * m + 1].toInt() and 0xFF) - 127.5f) / 127.5f
                    val ang = step * m
                    val c = cos(ang).toFloat()
                    val s = sin(ang).toFloat()
                    reSum += iVal * c + qVal * s
                    imSum += qVal * c - iVal * s
                }
                val mag = hypot(reSum, imSum) / 64f
                bins[k] = min(1f, ln(1f + mag * 4f))
                powerAcc += mag
            }
            lastDynamicRssi = (-95f + min(55f, powerAcc * 1.4f))
            pushTensorRow(bins)
        }
    }

    private fun pushTensorRow(row64: FloatArray) {
        synchronized(csiLock) {
            System.arraycopy(csiRows, 64, csiRows, 0, 31 * 64)
            System.arraycopy(row64, 0, csiRows, 31 * 64, 64)
        }
    }

    private fun closeConnection() {
        readerJob?.cancel()
        readerJob = null
        try {
            usbInterface?.let { connection?.releaseInterface(it) }
            connection?.close()
        } catch (_: Throwable) {
        }
        connection = null
        usbInterface = null
        activeMode = HardwareMode.NONE
    }

    private fun extractUsbDevice(intent: Intent): UsbDevice? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra(UsbManager.EXTRA_DEVICE)
        }
    }
}
