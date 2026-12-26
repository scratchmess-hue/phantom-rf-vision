package com.phantom.rfvision.export

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.ParcelFileDescriptor
import android.provider.MediaStore
import android.view.Surface
import com.phantom.rfvision.dsp.PhantomFrame
import com.phantom.rfvision.dsp.SlamSceneState
import com.phantom.rfvision.render.GhostRenderer
import com.phantom.rfvision.render.SarVisorState
import com.phantom.rfvision.render.VisionMode
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class ExportResult(
    val uri: Uri,
    val mimeType: String,
    val displayName: String,
    val previewBitmap: Bitmap? = null,
)

/**
 * 100% Offline Media Export Manager.
 *
 * 1. **Lossless `.PNG` Capture:** Renders full-resolution `ARGB_8888` frame via [GhostRenderer]
 *    and writes `Bitmap.CompressFormat.PNG` directly to `Pictures/PhantomRF/` via `MediaStore`.
 * 2. **Real-Time `.MP4` Video Recording:** Uses hardware `MediaCodec` (`video/avc`, 720x1280 @ 30 FPS,
 *    6 Mbps, `COLOR_FormatSurface`) + `MediaMuxer` writing into `Movies/PhantomRF/` via `MediaStore`
 *    with zero `MediaProjection` permission prompts and instant Android Share Sheet export.
 */
class MediaExportManager(private val context: Context) {

    private val stampFmt = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)

    // Dedicated offscreen GhostRenderer so export never collides with the UI thread's bitmap buffer
    private val exportRenderer = GhostRenderer()

    @Volatile
    var isRecording: Boolean = false
        private set

    private var recordJob: Job? = null
    private var activeVideoUri: Uri? = null
    private var activeVideoName: String = ""
    private var activePfd: ParcelFileDescriptor? = null

    /**
     * Save a 100% lossless `.PNG` snapshot of the live RF Vision canvas to Device Gallery.
     */
    suspend fun captureLosslessPng(
        frame: PhantomFrame,
        slam: SlamSceneState,
        mode: VisionMode,
        includeHud: Boolean,
        sarState: SarVisorState? = null,
        width: Int = 1080,
        height: Int = 1920,
    ): ExportResult? = withContext(Dispatchers.IO) {
        try {
            val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(bitmap)
            val timeSec = (System.currentTimeMillis() % 100_000L) / 1000f
            exportRenderer.renderFrame(
                canvas = canvas,
                width = width,
                height = height,
                frame = frame,
                slam = slam,
                timeSec = timeSec,
                mode = mode,
                sweepProgress = 0f,
                epochPulse = 0f,
                includeHud = includeHud,
                fps = 60,
                sarState = sarState,
            )

            val name = "PHANTOM_${mode.label.replace(" ", "_")}_${stampFmt.format(Date())}.png"
            val uri = savePngToMediaStore(bitmap, name) ?: return@withContext null
            val thumb = Bitmap.createScaledBitmap(bitmap, 136, 240, true)
            bitmap.recycle()
            ExportResult(uri = uri, mimeType = "image/png", displayName = name, previewBitmap = thumb)
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * Start real-time H.264 `.MP4` video recording rendered directly to a `MediaCodec` input surface.
     */
    fun startVideoRecording(
        scope: CoroutineScope,
        frameProvider: () -> PhantomFrame,
        slamProvider: () -> SlamSceneState,
        modeProvider: () -> VisionMode,
        hudProvider: () -> Boolean,
        sarProvider: () -> SarVisorState? = { null },
        onCompleted: (ExportResult?) -> Unit,
    ): Boolean {
        if (isRecording) return false
        val name = "PHANTOM_${modeProvider().label.replace(" ", "_")}_${stampFmt.format(Date())}.mp4"
        val (uri, pfd, legacyFile) = createVideoDestination(name) ?: return false

        isRecording = true
        activeVideoUri = uri
        activeVideoName = name
        activePfd = pfd

        recordJob = scope.launch(Dispatchers.IO) {
            val width = 720
            val height = 1280
            val fps = 30
            val bitrate = 6_000_000

            var codec: MediaCodec? = null
            var muxer: MediaMuxer? = null
            var inputSurface: Surface? = null
            var muxerStarted = false
            var trackIndex = -1
            var encodedFrames = 0L

            try {
                val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
                    setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
                    setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
                    setInteger(MediaFormat.KEY_FRAME_RATE, fps)
                    setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
                }

                codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC).apply {
                    configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                }
                inputSurface = codec.createInputSurface()
                codec.start()

                muxer = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && pfd != null) {
                    MediaMuxer(pfd.fileDescriptor, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                } else {
                    MediaMuxer(requireNotNull(legacyFile).absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
                }

                val bufferInfo = MediaCodec.BufferInfo()
                val startMs = System.currentTimeMillis()
                val frameIntervalMs = 1000L / fps

                while (isActive && isRecording) {
                    val tickStart = System.currentTimeMillis()
                    val tSec = (tickStart - startMs) / 1000f

                    val canvas = try {
                        inputSurface.lockHardwareCanvas()
                    } catch (_: Throwable) {
                        inputSurface.lockCanvas(null)
                    }
                    try {
                        exportRenderer.renderFrame(
                            canvas = canvas,
                            width = width,
                            height = height,
                            frame = frameProvider(),
                            slam = slamProvider(),
                            timeSec = tSec,
                            mode = modeProvider(),
                            sweepProgress = 0f,
                            epochPulse = 0f,
                            includeHud = hudProvider(),
                            fps = fps,
                            sarState = sarProvider(),
                        )
                    } finally {
                        inputSurface.unlockCanvasAndPost(canvas)
                    }
                    encodedFrames++

                    // Drain available encoded H.264 NAL packets into MP4 muxer
                    drainEncoder(codec, muxer, bufferInfo, endOfStream = false, trackIndexRef = { trackIndex }, onTrack = {
                        trackIndex = it
                        muxer.start()
                        muxerStarted = true
                    })

                    val spent = System.currentTimeMillis() - tickStart
                    if (spent < frameIntervalMs) {
                        delay(frameIntervalMs - spent)
                    }
                }

                // Signal end-of-stream and flush remaining frames cleanly
                codec.signalEndOfInputStream()
                drainEncoder(codec, muxer, bufferInfo, endOfStream = true, trackIndexRef = { trackIndex }, onTrack = {
                    trackIndex = it
                    muxer.start()
                    muxerStarted = true
                })
            } catch (_: Throwable) {
                encodedFrames = 0L
            } finally {
                isRecording = false
                try {
                    codec?.stop()
                    codec?.release()
                } catch (_: Throwable) {
                }
                try {
                    inputSurface?.release()
                } catch (_: Throwable) {
                }
                try {
                    if (muxerStarted) muxer?.stop()
                    muxer?.release()
                } catch (_: Throwable) {
                }
                try {
                    pfd?.close()
                } catch (_: Throwable) {
                }
                activePfd = null

                val result = if (encodedFrames > 3L && muxerStarted) {
                    finalizeMediaStorePending(uri)
                    ExportResult(uri = uri, mimeType = "video/mp4", displayName = name)
                } else {
                    try {
                        context.contentResolver.delete(uri, null, null)
                    } catch (_: Throwable) {
                    }
                    null
                }
                withContext(Dispatchers.Main) {
                    onCompleted(result)
                }
            }
        }
        return true
    }

    fun stopVideoRecording() {
        isRecording = false
    }

    /** Launch native Android Share Sheet for any saved PNG or MP4 `content://` URI. */
    fun shareExport(result: ExportResult) {
        try {
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = result.mimeType
                putExtra(Intent.EXTRA_STREAM, result.uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            val chooser = Intent.createChooser(intent, "Share PHANTOM Capture").apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(chooser)
        } catch (_: Throwable) {
        }
    }

    private fun drainEncoder(
        codec: MediaCodec,
        muxer: MediaMuxer,
        bufferInfo: MediaCodec.BufferInfo,
        endOfStream: Boolean,
        trackIndexRef: () -> Int,
        onTrack: (Int) -> Unit,
    ) {
        val timeoutUs = if (endOfStream) 15_000L else 0L
        var loops = 0
        while (loops < 64) {
            loops++
            val outIdx = codec.dequeueOutputBuffer(bufferInfo, timeoutUs)
            when {
                outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!endOfStream) break
                }
                outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    if (trackIndexRef() < 0) {
                        val idx = muxer.addTrack(codec.outputFormat)
                        onTrack(idx)
                    }
                }
                outIdx >= 0 -> {
                    val encodedData = codec.getOutputBuffer(outIdx)
                    if (encodedData != null && bufferInfo.size > 0 &&
                        (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0 &&
                        trackIndexRef() >= 0
                    ) {
                        encodedData.position(bufferInfo.offset)
                        encodedData.limit(bufferInfo.offset + bufferInfo.size)
                        muxer.writeSampleData(trackIndexRef(), encodedData, bufferInfo)
                    }
                    codec.releaseOutputBuffer(outIdx, false)
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                        break
                    }
                }
            }
        }
    }

    private fun savePngToMediaStore(bitmap: Bitmap, displayName: String): Uri? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, displayName)
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/PhantomRF")
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
            resolver.openOutputStream(uri)?.use { out ->
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            }
            finalizeMediaStorePending(uri)
            uri
        } else {
            val dir = File(
                context.getExternalFilesDir(Environment.DIRECTORY_PICTURES),
                "PhantomRF",
            ).apply { mkdirs() }
            val file = File(dir, displayName)
            FileOutputStream(file).use { out ->
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
            }
            Uri.fromFile(file)
        }
    }

    private fun createVideoDestination(displayName: String): Triple<Uri, ParcelFileDescriptor?, File?>? {
        return try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Video.Media.DISPLAY_NAME, displayName)
                    put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                    put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/PhantomRF")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
                val resolver = context.contentResolver
                val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values) ?: return null
                val pfd = resolver.openFileDescriptor(uri, "rw") ?: return null
                Triple(uri, pfd, null)
            } else {
                val dir = File(
                    context.getExternalFilesDir(Environment.DIRECTORY_MOVIES),
                    "PhantomRF",
                ).apply { mkdirs() }
                val file = File(dir, displayName)
                Triple(Uri.fromFile(file), null, file)
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun finalizeMediaStorePending(uri: Uri) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            try {
                val done = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
                context.contentResolver.update(uri, done, null, null)
            } catch (_: Throwable) {
            }
        }
    }
}
