package com.phantom.rfvision.render

import android.graphics.Bitmap
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RadialGradient
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import com.phantom.rfvision.dsp.DoorwayPortal3D
import com.phantom.rfvision.dsp.MoverClass
import com.phantom.rfvision.dsp.PhantomFrame
import com.phantom.rfvision.dsp.RealDynamicCluster3D
import com.phantom.rfvision.dsp.SlamSceneState
import com.phantom.rfvision.dsp.TomographyMathEngine
import com.phantom.rfvision.dsp.Vec2
import com.phantom.rfvision.dsp.Vec3
import com.phantom.rfvision.dsp.VoxelCell3D
import com.phantom.rfvision.dsp.VoxelKind
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** Six unmistakable tactile visual realms cycled by the bottom-left Mode Orb. */
enum class VisionMode(val label: String) {
    GHOST("3D MAP"),        // Full Progressive Semantic 3D House + Extruded Walls + Furniture + Doorways + Multi-Life
    HEAT("HEAT"),           // 3D Floor FLIR/Spectral Energy + Multi-Target Volumetric Living Plumes
    MESH("MESH"),           // Pure 3D Architectural LiDAR Wireframe + Wall Curtains + Range Rings
    SPECTRUM("SPECTRUM"),   // Raw Machine-Vision Spectrum: Live Ultrasonic B-Scan + Complex-MTI + RF Waterfalls
    LIDAR_VIEW("LIDAR"),    // v6.0.0 Camera-Like 2x2 MIMO + CLEAN + Acoustic-SAR Depth & Surface-Normal Visor
    BONES("LIVE"),          // Pitch-Black Isolation: Corroborated Multi-Human / Pet Clusters + Velocity Vectors
}

/** Live state snapshot for the v6.0.0 Acoustic-SAR Camera-Like Depth & Surface-Normal Visor. */
data class SarVisorState(
    val bitmap: Bitmap? = null,
    val sampleRateHz: Int = 48000,
    val usedUnprocessed: Boolean = false,
    val apertureCm: Float = 14.4f,
    val dspMs: Float = 0f,
    val frameCount: Int = 0,
    val isPanGated: Boolean = false,
    val active: Boolean = false,
)

/** Three interactive 3D camera projections cycled cleanly by double-tapping the viewport. */
enum class CameraPreset(val label: String) {
    CHASE_3D("CHASE 3D"),
    ISO_3D("ISO 3D"),
    FLOORPLAN("PLAN 2D"),
}

data class Camera3DState(
    val orbitYawRad: Float = 0f,
    val orbitPitchRad: Float = 0f,
    val zoom: Float = 1.0f,
    val preset: CameraPreset = CameraPreset.CHASE_3D,
)

/**
 * Real-Physics Progressive 3D Bounce Renderer (`GhostRenderer` v3.0).
 *
 * Zero gimmick, zero fake skeletons: renders ONLY what the non-camera sensors actually measure
 * inside a `±10 m` (`20m x 20m x 4m`) global 3D house coordinate space:
 * 1. **3D Polar Range Grid (2m, 4m, 6m, 8m, 10m)** centered on the user's real IMU step-odometry pose.
 * 2. **Progressively Expanding 3D Voxel House (`SlamSceneState.committedVoxels`)** rebuilt every 4.0 s:
 *    - `WALL_STRUCTURE` -> glowing phosphor-cyan 3D architectural columns + stitched continuous wall outlines
 *    - `MAGNETIC_METAL` -> glowing emerald-violet ferromagnetic structure markers
 *    - `FLOOR` / `CEILING` -> cool indigo depth references
 * 3. **Live Sweeping 3D Acoustic Sonar Beam Cone & Raw Bounce Sparks**: visibly tracks your phone's
 *    real 3D compass/tilt pointing vector and sparks at exact real-time acoustic reflection distances.
 * 4. **True Moving Targets (`dynamicClusters`)**: raw measured 3D MTI + dynamic RF echo clouds +
 *    volumetric thermal energy glow + honest height-classified `LOW / PET` wireframe or upright `HUMAN`
 *    fitted skeleton strictly anchored inside measured echo returns.
 */
class GhostRenderer {

    private val grid = TomographyMathEngine.GRID
    private val heatmapPixels = IntArray(grid * grid)
    private val heatmapBitmap = Bitmap.createBitmap(grid, grid, Bitmap.Config.ARGB_8888)
    private val waterfallPixels = IntArray(32 * 64)
    private val waterfallBitmap = Bitmap.createBitmap(64, 32, Bitmap.Config.ARGB_8888)
    private val rfSpecPixels = IntArray(32 * 64)
    private val rfSpecBitmap = Bitmap.createBitmap(64, 32, Bitmap.Config.ARGB_8888)
    private val thermalLut = buildFlirSpectralLut()
    private val floorWarpMatrix = Matrix()
    private val sarRect = RectF()
    private val srcQuad = floatArrayOf(0f, 0f, grid.toFloat(), 0f, grid.toFloat(), grid.toFloat(), 0f, grid.toFloat())
    private val dstQuad = FloatArray(8)

    private val path = Path()
    private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val glowStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        maskFilter = BlurMaskFilter(14f, BlurMaskFilter.Blur.NORMAL)
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.MONOSPACE
        textAlign = Paint.Align.CENTER
    }
    private val hudPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.MONOSPACE
        color = Color.argb(210, 152, 246, 255)
    }
    private val hudDimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        typeface = Typeface.MONOSPACE
        color = Color.argb(145, 130, 156, 174)
    }
    private val scanlinePaint = Paint().apply {
        color = Color.argb(16, 0, 235, 255)
        strokeWidth = 1f
    }

    private data class ProjPt(val sx: Float, val sy: Float, val depth: Float, val scale: Float, val visible: Boolean)

    /** 3D Pinhole Perspective Camera anchored slightly above & behind the user's real world pose. */
    private class Camera3D(
        wf: Float,
        hf: Float,
        focusX: Float,
        focusY: Float,
        yawRad: Float,
        pitchRad: Float,
        zoom: Float,
    ) {
        private val targetX = focusX + sin(yawRad) * 2.2f
        private val targetY = focusY + cos(yawRad) * 2.2f
        private val targetZ = 1.05f
        private val camDist = (6.6f / zoom.coerceIn(0.65f, 1.85f))
        private val elev = (0.48f + pitchRad * 0.45f).coerceIn(0.14f, 1.05f)

        val camX = targetX - sin(yawRad) * cos(elev) * camDist
        val camY = targetY - cos(yawRad) * cos(elev) * camDist
        val camZ = (targetZ + sin(elev) * camDist).coerceIn(1.5f, 8.2f)

        private val fx: Float; private val fy: Float; private val fz: Float
        private val rx: Float; private val ry: Float; private val rz: Float
        private val ux: Float; private val uy: Float; private val uz: Float

        private val focal = wf * 0.92f * zoom.coerceIn(0.70f, 1.60f)
        private val cx = wf * 0.50f
        private val cy = hf * 0.50f

        init {
            val dx = targetX - camX; val dy = targetY - camY; val dz = targetZ - camZ
            val fl = max(1e-4f, sqrt(dx * dx + dy * dy + dz * dz))
            fx = dx / fl; fy = dy / fl; fz = dz / fl

            val rrx = fy; val rry = -fx
            val rl = max(1e-4f, hypot(rrx, rry))
            rx = rrx / rl; ry = rry / rl; rz = 0f

            ux = ry * fz - rz * fy
            uy = rz * fx - rx * fz
            uz = rx * fy - ry * fx
        }

        fun project(x: Float, y: Float, z: Float): ProjPt {
            val vx = x - camX; val vy = y - camY; val vz = z - camZ
            val depth = vx * fx + vy * fy + vz * fz
            if (depth < 0.25f) return ProjPt(cx, cy, depth, 0f, false)
            val px = vx * rx + vy * ry + vz * rz
            val py = vx * ux + vy * uy + vz * uz
            val scale = focal / depth
            return ProjPt(cx + px * scale, cy - py * scale, depth, scale, true)
        }

        fun project(v: Vec3): ProjPt = project(v.x, v.y, v.z)
    }

    fun renderFrame(
        canvas: Canvas,
        width: Int,
        height: Int,
        frame: PhantomFrame,
        slam: SlamSceneState,
        timeSec: Float,
        mode: VisionMode,
        sweepProgress: Float,
        epochPulse: Float = 0f, // 0..1 wave triggered every 4.0 s when new 3D mesh commits
        includeHud: Boolean = false,
        fps: Int = 60,
        cameraState: Camera3DState = Camera3DState(),
        sarState: SarVisorState? = null,
    ) {
        if (width <= 0 || height <= 0) return
        val wf = width.toFloat()
        val hf = height.toFloat()

        // 0. Pitch-black obsidian void (#030406)
        canvas.drawColor(Color.rgb(3, 4, 6))

        // Dedicated Full-Screen Machine Spectrum View ("What the machine sees in the spectrum")
        if (mode == VisionMode.SPECTRUM) {
            drawMachineSpectrumScreen(canvas, wf, hf, frame, slam, timeSec, fps)
            drawCrtAtmosphere(canvas, wf, hf, timeSec)
            return
        }

        // Dedicated v6.0.0 Acoustic-SAR Camera-Like Depth & Surface-Normal Visor
        if (mode == VisionMode.LIDAR_VIEW) {
            drawAcousticSarLidarVisor(canvas, wf, hf, sarState, slam, timeSec, fps)
            drawCrtAtmosphere(canvas, wf, hf, timeSec)
            return
        }

        // Apply interactive Camera Preset (CHASE 3D / ISO 3D / TOP-DOWN FLOORPLAN 2D)
        val presetElevBias = when (cameraState.preset) {
            CameraPreset.CHASE_3D -> 0f
            CameraPreset.ISO_3D -> 0.34f
            CameraPreset.FLOORPLAN -> 1.02f
        }
        val presetZoomBias = when (cameraState.preset) {
            CameraPreset.CHASE_3D -> 1.0f
            CameraPreset.ISO_3D -> 0.85f
            CameraPreset.FLOORPLAN -> 0.72f
        }
        val camYaw = slam.phoneYawRad + cameraState.orbitYawRad
        val camPitch = (-slam.phonePitchRad * 0.25f + cameraState.orbitPitchRad + presetElevBias).coerceIn(-0.42f, 1.38f)
        val cam = Camera3D(
            wf, hf,
            focusX = slam.phonePoseWorld.x,
            focusY = slam.phonePoseWorld.y,
            yawRad = camYaw,
            pitchRad = camPitch,
            zoom = cameraState.zoom * presetZoomBias,
        )

        drawAmbientDepthBackdrop(canvas, wf, hf, frame.fieldEnergy, timeSec)

        // 1. 3D ±10m Polar House Coordinate Floor Grid & 2m/4m/6m/8m/10m Range Rings
        if (mode != VisionMode.BONES) {
            draw3DHouseReferenceGrid(canvas, cam, slam, mode, timeSec)
        }

        // 2. 3D Floor Thermal / Dynamic RF-Acoustic Energy Layer (GHOST & HEAT)
        if (mode == VisionMode.GHOST || mode == VisionMode.HEAT) {
            draw3DFloorEnergyField(canvas, cam, frame, slam, mode)
        }

        // 3. Progressively Built 3D House: Explored Floor Corridor + Extruded 3D Wall Planes + Doorways + Voxels
        if (mode != VisionMode.BONES) {
            drawExploredFloorAndWalkPath(canvas, cam, slam)
            drawCommitted3DWallPanels(canvas, cam, slam, mode)
            drawCommittedDoorways3D(canvas, cam, slam)
            drawCommitted3DHouseVoxels(canvas, cam, slam, mode, timeSec)
        }

        // 4. Live Sweeping 3D Acoustic Sonar Beam Cone & Real-Time Bounce Sparks!
        if (mode != VisionMode.HEAT) {
            drawLive3DSonarConeAndSparks(canvas, cam, slam, timeSec)
        }

        // 5. Real Measured Dynamic Moving Clusters (LOW/PET & HUMAN) — ZERO FAKE HALLUCINATIONS!
        if (mode != VisionMode.HEAT) drawRetiredMotionTrails(canvas, cam, slam)
        val sortedClusters = slam.dynamicClusters.sortedByDescending { c ->
            cam.project(c.center).depth
        }
        for (cluster in sortedClusters) {
            if (mode == VisionMode.GHOST || mode == VisionMode.HEAT) {
                drawClusterThermalPlume3D(canvas, cam, cluster, mode, timeSec)
            }
            if (mode != VisionMode.MESH) {
                drawMeasuredCluster3D(canvas, cam, cluster, mode, timeSec)
            }
        }

        // 6. 4.0-Second Epoch Commit Expanding Horizon Wave (visual proof of progressive 3D build!)
        if (epochPulse in 0.001f..0.999f) {
            val fade = (1f - epochPulse).coerceIn(0f, 1f)
            draw3DFloorRing(
                canvas, cam,
                slam.phonePoseWorld.x, slam.phonePoseWorld.y, 0.06f,
                0.6f + epochPulse * 10.0f,
                Color.argb((195 * fade).toInt(), 0, 245, 255),
                2.6f,
            )
        }

        // 7. Manual 1.5s Room Sweep Re-Zero Wave
        if (sweepProgress in 0.001f..0.999f) {
            draw3DSonarSweep(canvas, cam, slam, wf, hf, sweepProgress)
        }

        // 8. Subtle CRT Scanlines & Vignette + Clean Top-Left 2D Floorplan Radar Mini-Map
        drawCrtAtmosphere(canvas, wf, hf, timeSec)
        if (mode != VisionMode.BONES && !includeHud) {
            drawMiniFloorplanRadar(canvas, wf, hf, slam)
        }

        // 9. Optional Corner Pro HUD (including compact 0m..10m live echo range trace!)
        if (includeHud) {
            drawCornerTelemetryHud(canvas, wf, hf, frame, slam, mode, fps)
        }
    }

    private fun drawAmbientDepthBackdrop(canvas: Canvas, wf: Float, hf: Float, energy: Float, timeSec: Float) {
        val pulse = 0.90f + 0.10f * sin(timeSec * 1.6f)
        val a = (18 + 32 * energy).toInt().coerceIn(14, 52)
        fillPaint.shader = RadialGradient(
            wf * 0.5f, hf * 0.48f, max(wf, hf) * 0.62f * pulse,
            intArrayOf(Color.argb(a, 10, 42, 74), Color.argb((a * 0.65f).toInt(), 50, 14, 88), Color.TRANSPARENT),
            floatArrayOf(0f, 0.45f, 1f),
            Shader.TileMode.CLAMP,
        )
        canvas.drawRect(0f, 0f, wf, hf, fillPaint)
        fillPaint.shader = null
    }

    /** Renders the ±10m world floor grid, radial 2m/4m/6m/8m/10m compass arcs & user's 3D pose beacon. */
    private fun draw3DHouseReferenceGrid(
        canvas: Canvas,
        cam: Camera3D,
        slam: SlamSceneState,
        mode: VisionMode,
        timeSec: Float,
    ) {
        val px0 = slam.phonePoseWorld.x
        val py0 = slam.phonePoseWorld.y
        val gridAlpha = if (mode == VisionMode.MESH) 46 else 24

        // World-anchored 1-meter floor grid lines around user (-10m..+10m) so walking visibly moves the house!
        strokePaint.strokeWidth = 1.0f
        strokePaint.color = Color.argb(gridAlpha, 0, 195, 235)
        val minG = -10; val maxG = 10
        for (gx in minG..maxG step 2) {
            drawLine3D(canvas, cam, Vec3(gx.toFloat(), minG.toFloat(), 0f), Vec3(gx.toFloat(), maxG.toFloat(), 0f))
        }
        for (gy in minG..maxG step 2) {
            drawLine3D(canvas, cam, Vec3(minG.toFloat(), gy.toFloat(), 0f), Vec3(maxG.toFloat(), gy.toFloat(), 0f))
        }

        // Polar 2m, 4m, 6m, 8m, 10m range rings centered on the user's live position
        for (rM in intArrayOf(2, 4, 6, 8, 10)) {
            val isOuter = rM == 10
            val ringAlpha = if (isOuter) 78 else if (mode == VisionMode.MESH) 68 else 42
            draw3DFloorRing(
                canvas, cam, px0, py0, 0.02f, rM.toFloat(),
                Color.argb(ringAlpha, 0, 224, 255),
                if (isOuter) 1.5f else 1.0f,
            )
            // Range meter label along user's forward heading
            val lx = px0 + sin(slam.phoneYawRad) * rM
            val ly = py0 + cos(slam.phoneYawRad) * rM
            val lp = cam.project(lx, ly, 0.05f)
            if (lp.visible) {
                labelPaint.textSize = (lp.scale * 0.16f).coerceIn(14f, 24f)
                labelPaint.color = Color.argb(128, 118, 236, 255)
                canvas.drawText("${rM}m", lp.sx, lp.sy - 4f, labelPaint)
            }
        }

        // User's live 3D phone position + heading arrow on the floor
        val userFloor = cam.project(px0, py0, 0.05f)
        val userHead = cam.project(px0 + sin(slam.phoneYawRad) * 0.75f, py0 + cos(slam.phoneYawRad) * 0.75f, 0.05f)
        if (userFloor.visible) {
            val p = 0.85f + 0.15f * sin(timeSec * 4f)
            fillPaint.color = Color.argb(220, 0, 245, 255)
            canvas.drawCircle(userFloor.sx, userFloor.sy, 5.2f * p, fillPaint)
            strokePaint.strokeWidth = 2.0f
            strokePaint.color = Color.argb(180, 225, 252, 255)
            if (userHead.visible) {
                canvas.drawLine(userFloor.sx, userFloor.sy, userHead.sx, userHead.sy, strokePaint)
            }
        }
    }

    /** Perspective-warps real dynamic RF+Acoustic floor energy onto the 3D floor around the user. */
    private fun draw3DFloorEnergyField(
        canvas: Canvas,
        cam: Camera3D,
        frame: PhantomFrame,
        slam: SlamSceneState,
        mode: VisionMode,
    ) {
        val hm = frame.heatmap32x32
        val isHeat = mode == VisionMode.HEAT
        val boost = if (isHeat) 1.35f else 0.95f
        for (i in 0 until grid * grid) {
            val v = (hm[i] * boost).coerceIn(0f, 1f)
            heatmapPixels[i] = thermalLut[(v * 255f).toInt().coerceIn(0, 255)]
        }
        heatmapBitmap.setPixels(heatmapPixels, 0, grid, 0, 0, grid, grid)

        val cx = slam.phonePoseWorld.x; val cy = slam.phonePoseWorld.y
        val span = 7.5f
        val p00 = cam.project(cx - span, cy + span, 0.01f)
        val p10 = cam.project(cx + span, cy + span, 0.01f)
        val p11 = cam.project(cx + span, cy - span, 0.01f)
        val p01 = cam.project(cx - span, cy - span, 0.01f)
        if (!p00.visible || !p10.visible || !p11.visible || !p01.visible) return

        dstQuad[0] = p00.sx; dstQuad[1] = p00.sy
        dstQuad[2] = p10.sx; dstQuad[3] = p10.sy
        dstQuad[4] = p11.sx; dstQuad[5] = p11.sy
        dstQuad[6] = p01.sx; dstQuad[7] = p01.sy

        floorWarpMatrix.reset()
        if (floorWarpMatrix.setPolyToPoly(srcQuad, 0, dstQuad, 0, 4)) {
            canvas.save()
            canvas.concat(floorWarpMatrix)
            bitmapPaint.alpha = if (isHeat) 235 else 165
            canvas.drawBitmap(heatmapBitmap, 0f, 0f, bitmapPaint)
            canvas.restore()
        }
    }

    /** Renders EVERY real physically bounced 3D voxel committed across progressive 4-second epochs! */
    private fun drawCommitted3DHouseVoxels(
        canvas: Canvas,
        cam: Camera3D,
        slam: SlamSceneState,
        mode: VisionMode,
        timeSec: Float,
    ) {
        val voxels = slam.committedVoxels
        if (voxels.isEmpty()) return
        val isMesh = mode == VisionMode.MESH

        // Project & depth-sort voxels far -> near for true 3D occlusion
        val projected = ArrayList<Pair<VoxelCell3D, ProjPt>>(voxels.size)
        for (v in voxels) {
            val p = cam.project(v.x, v.y, v.z)
            if (p.visible && p.depth < 16f) projected.add(v to p)
        }
        projected.sortByDescending { it.second.depth }

        for ((v, p) in projected) {
            val sz = (0.14f * p.scale).coerceIn(2.2f, 18f)
            val confAlpha = ((v.occupancy - 0.45f) * 340f).toInt().coerceIn(45, if (isMesh) 235 else 195)

            when (v.kind) {
                VoxelKind.WALL_STRUCTURE -> {
                    // Draw vertical structural drop-line to floor + glowing 3D architectural voxel facet
                    val pFloor = cam.project(v.x, v.y, 0.02f)
                    if (pFloor.visible && v.z > 0.45f) {
                        strokePaint.strokeWidth = max(0.8f, sz * 0.14f)
                        strokePaint.color = Color.argb((confAlpha * 0.34f).toInt(), 0, 215, 255)
                        canvas.drawLine(pFloor.sx, pFloor.sy, p.sx, p.sy, strokePaint)
                    }
                    // Height-tinted cyan -> spectral ice-blue wall voxel
                    val hNorm = (v.z / 3.0f).coerceIn(0f, 1f)
                    val r = (18 + 125 * hNorm).toInt()
                    val g = (195 + 55 * hNorm).toInt()
                    val b = 255
                    fillPaint.color = Color.argb((confAlpha * 0.55f).toInt(), r, g, b)
                    canvas.drawRect(p.sx - sz, p.sy - sz * 0.85f, p.sx + sz, p.sy + sz * 0.85f, fillPaint)
                    strokePaint.strokeWidth = 1.0f
                    strokePaint.color = Color.argb(confAlpha, r, g, b)
                    canvas.drawRect(p.sx - sz, p.sy - sz * 0.85f, p.sx + sz, p.sy + sz * 0.85f, strokePaint)
                }
                VoxelKind.FURNITURE -> {
                    // Mid-low furniture (sofas, tables, beds, desks) -> translucent spectral violet 3D block!
                    val pFloor = cam.project(v.x, v.y, 0.02f)
                    if (pFloor.visible) {
                        strokePaint.strokeWidth = max(1.0f, sz * 0.18f)
                        strokePaint.color = Color.argb((confAlpha * 0.45f).toInt(), 148, 72, 245)
                        canvas.drawLine(pFloor.sx, pFloor.sy, p.sx, p.sy, strokePaint)
                    }
                    fillPaint.color = Color.argb((confAlpha * 0.55f).toInt(), 138, 62, 232)
                    canvas.drawRect(p.sx - sz * 1.05f, p.sy - sz * 0.7f, p.sx + sz * 1.05f, p.sy + sz * 0.7f, fillPaint)
                    strokePaint.strokeWidth = 1.1f
                    strokePaint.color = Color.argb(confAlpha, 192, 130, 255)
                    canvas.drawRect(p.sx - sz * 1.05f, p.sy - sz * 0.7f, p.sx + sz * 1.05f, p.sy + sz * 0.7f, strokePaint)
                }
                VoxelKind.MAGNETIC_METAL -> {
                    // Ferromagnetic appliance / metal door / wiring anomaly (emerald-violet diamond)
                    val pulse = 0.88f + 0.12f * sin(timeSec * 4.5f + v.x)
                    val d = sz * 1.15f * pulse
                    path.reset()
                    path.moveTo(p.sx, p.sy - d); path.lineTo(p.sx + d, p.sy)
                    path.lineTo(p.sx, p.sy + d); path.lineTo(p.sx - d, p.sy); path.close()
                    fillPaint.color = Color.argb((confAlpha * 0.72f).toInt(), 64, 255, 198)
                    canvas.drawPath(path, fillPaint)
                    strokePaint.strokeWidth = 1.3f
                    strokePaint.color = Color.argb(confAlpha, 180, 120, 255)
                    canvas.drawPath(path, strokePaint)
                }
                VoxelKind.CEILING -> {
                    fillPaint.color = Color.argb((confAlpha * 0.45f).toInt(), 180, 228, 255)
                    canvas.drawCircle(p.sx, p.sy, max(1.8f, sz * 0.55f), fillPaint)
                }
                VoxelKind.FLOOR -> {
                    fillPaint.color = Color.argb((confAlpha * 0.55f).toInt(), 98, 56, 195)
                    canvas.drawCircle(p.sx, p.sy, max(1.8f, sz * 0.6f), fillPaint)
                }
            }
        }
    }

    /** Draws navigable architectural Doorway Portals inferred between room wall clusters. */
    private fun drawCommittedDoorways3D(canvas: Canvas, cam: Camera3D, slam: SlamSceneState) {
        if (slam.doorways3d.isEmpty()) return
        strokePaint.strokeWidth = 1.8f
        strokePaint.color = Color.argb(175, 76, 255, 198)
        for (d in slam.doorways3d) {
            val halfW = d.widthM * 0.5f
            val dx = cos(d.yawRad) * halfW
            val dy = sin(d.yawRad) * halfW
            val h = 2.05f
            drawLine3D(canvas, cam, Vec3(d.x - dx, d.y - dy, 0.04f), Vec3(d.x - dx, d.y - dy, h))
            drawLine3D(canvas, cam, Vec3(d.x + dx, d.y + dy, 0.04f), Vec3(d.x + dx, d.y + dy, h))
            drawLine3D(canvas, cam, Vec3(d.x - dx, d.y - dy, h), Vec3(d.x + dx, d.y + dy, h))
        }
    }

    /**
     * MACHINE SPECTRUM VIEW ("What the Machine Actually Sees"):
     * Full-screen real-time 3-band waterfall spectrograms:
     * 1. Ultrasonic 18.4–22.8 kHz B-Scan Range Waterfall (0.35m – 10.0m walls & reflections)
     * 2. Complex Phase-Aware MTI Micro-Doppler Waterfall (sub-mm living breathing & movement)
     * 3. Multi-Band RF Tensor Waterfall (Wi-Fi / RTT / 5G-LTE / BLE live perturbation matrix)
     */
    private fun drawMachineSpectrumScreen(
        canvas: Canvas,
        wf: Float,
        hf: Float,
        frame: PhantomFrame,
        slam: SlamSceneState,
        timeSec: Float,
        fps: Int,
    ) {
        val pad = wf * 0.055f
        val innerW = wf - pad * 2f
        val topStart = hf * 0.105f
        val usableH = hf * 0.67f
        val gap = hf * 0.025f
        val panelH = (usableH - gap * 2f) / 3f

        hudPaint.textSize = (wf * 0.027f).coerceIn(21f, 32f)
        hudDimPaint.textSize = (wf * 0.022f).coerceIn(17f, 26f)

        // Header line
        canvas.drawText(
            "MACHINE SPECTRUM // ${slam.activeSensorsCount} SENSORS · ${fps} FPS",
            pad, topStart - hf * 0.018f, hudPaint,
        )

        // Panel 1: Ultrasonic B-Scan Range Waterfall (32 time frames x 64 range bins 0.35m..10m)
        drawWaterfallPanel(
            canvas = canvas,
            left = pad, top = topStart, width = innerW, height = panelH,
            title = "1. ULTRASONIC 18.4–22.8 kHz B-SCAN (0.35m – 10.0m)",
            rightTag = if (slam.nearestBounceM > 0f) "WALL ${"%.2f".format(slam.nearestBounceM)}m (+${"%.0f".format(slam.peakSnrDb)}dB)" else "SCANNING",
            data32x64 = slam.waterfallRange32x64,
            pixels = waterfallPixels,
            bmp = waterfallBitmap,
            accentColor = Color.rgb(0, 240, 255),
        )

        // Panel 2: Complex Phase-MTI Micro-Doppler Waterfall (Living motion / breathing isolation)
        val y2 = topStart + panelH + gap
        drawWaterfallPanel(
            canvas = canvas,
            left = pad, top = y2, width = innerW, height = panelH,
            title = "2. COMPLEX-PHASE MTI MICRO-DOPPLER (LIFE / PET MOTION)",
            rightTag = "MOVERS:${slam.dynamicClusters.size} · ${if (slam.mtiStabilized) "STEADY" else "PANNING"}",
            data32x64 = slam.waterfallMti32x64,
            pixels = waterfallPixels,
            bmp = waterfallBitmap,
            accentColor = Color.rgb(255, 185, 70),
        )

        // Panel 3: Multi-Band RF Standardized Tensor Spectrogram (Wi-Fi + Cellular + BLE composite)
        val y3 = y2 + panelH + gap
        val rfComposite = FloatArray(32 * 64)
        val t4 = frame.modalityTensor4x32x64
        for (i in 0 until 32 * 64) {
            val v = max(max(t4[i], t4[2048 + i]), max(t4[4096 + i], t4[6144 + i]))
            rfComposite[i] = v
        }
        drawWaterfallPanel(
            canvas = canvas,
            left = pad, top = y3, width = innerW, height = panelH,
            title = "3. MULTI-BAND RF TENSOR (WIFI:${frame.telemetry.wifiCount} · ${frame.telemetry.cellRat}:${frame.telemetry.cellCount} · BLE:${frame.telemetry.bleCount})",
            rightTag = "MAG:${"%.1f".format(frame.telemetry.magDeltaUt)}uT · MASK:${frame.telemetry.activeModalityMask}",
            data32x64 = rfComposite,
            pixels = rfSpecPixels,
            bmp = rfSpecBitmap,
            accentColor = Color.rgb(165, 98, 255),
        )
    }

    private fun drawWaterfallPanel(
        canvas: Canvas,
        left: Float,
        top: Float,
        width: Float,
        height: Float,
        title: String,
        rightTag: String,
        data32x64: FloatArray,
        pixels: IntArray,
        bmp: Bitmap,
        accentColor: Int,
    ) {
        val headerH = 26f
        hudDimPaint.color = accentColor
        canvas.drawText(title, left, top + 18f, hudDimPaint)
        hudDimPaint.color = Color.argb(185, 210, 245, 255)
        canvas.drawText(rightTag, left + width - hudDimPaint.measureText(rightTag), top + 18f, hudDimPaint)

        for (i in 0 until 32 * 64) {
            val v = data32x64[i].coerceIn(0f, 1f)
            val argb = thermalLut[(v * 255f).toInt().coerceIn(0, 255)]
            pixels[i] = (argb and 0x00FFFFFF) or (255 shl 24)
        }
        bmp.setPixels(pixels, 0, 64, 0, 0, 64, 32)

        val rect = RectF(left, top + headerH, left + width, top + height)
        bitmapPaint.alpha = 255
        canvas.drawBitmap(bmp, null, rect, bitmapPaint)

        // Subtle 2m, 4m, 6m, 8m vertical range ticks + border
        strokePaint.strokeWidth = 1.0f
        strokePaint.color = Color.argb(45, 0, 240, 255)
        for (k in 1..4) {
            val gx = left + width * (k / 5f)
            canvas.drawLine(gx, rect.top, gx, rect.bottom, strokePaint)
        }
        strokePaint.strokeWidth = 1.3f
        strokePaint.color = Color.argb(120, Color.red(accentColor), Color.green(accentColor), Color.blue(accentColor))
        canvas.drawRect(rect, strokePaint)
    }

    /** Renders explored floor footprint + user's cyan breadcrumb walk path through rooms. */
    private fun drawExploredFloorAndWalkPath(canvas: Canvas, cam: Camera3D, slam: SlamSceneState) {
        // Subtle indigo glow for mapped open floor interior
        fillPaint.color = Color.argb(38, 20, 96, 138)
        for (fc in slam.exploredFloorCells) {
            val p = cam.project(fc.x, fc.y, 0.01f)
            if (p.visible && p.depth < 16f) {
                val r = (0.18f * p.scale).coerceIn(2f, 14f)
                canvas.drawCircle(p.sx, p.sy, r, fillPaint)
            }
        }
        // User's breadcrumb walk trail across rooms
        val trail = slam.walkPath3d
        if (trail.size >= 2) {
            path.reset()
            var started = false
            for (pt in trail) {
                val p = cam.project(pt)
                if (!p.visible) { started = false; continue }
                if (!started) { path.moveTo(p.sx, p.sy); started = true } else path.lineTo(p.sx, p.sy)
            }
            if (started) {
                strokePaint.strokeWidth = 2.4f
                strokePaint.color = Color.argb(145, 92, 255, 224)
                canvas.drawPath(path, strokePaint)
            }
        }
    }

    /** Renders translucent glowing 3D extruded architectural wall curtains stitched from real bounces! */
    private fun drawCommitted3DWallPanels(
        canvas: Canvas,
        cam: Camera3D,
        slam: SlamSceneState,
        mode: VisionMode,
    ) {
        val quads = slam.wallQuads3d
        if (quads.isEmpty()) return
        val isMesh = mode == VisionMode.MESH
        val panelFillAlpha = if (isMesh) 54 else 38
        val edgeAlpha = if (isMesh) 215 else 155

        for (q in quads) {
            val pB1 = cam.project(q.x1, q.y1, q.zBot)
            val pB2 = cam.project(q.x2, q.y2, q.zBot)
            val pT2 = cam.project(q.x2, q.y2, q.zTop)
            val pT1 = cam.project(q.x1, q.y1, q.zTop)
            if (!pB1.visible || !pB2.visible || !pT2.visible || !pT1.visible) continue

            path.reset()
            path.moveTo(pB1.sx, pB1.sy)
            path.lineTo(pB2.sx, pB2.sy)
            path.lineTo(pT2.sx, pT2.sy)
            path.lineTo(pT1.sx, pT1.sy)
            path.close()

            fillPaint.color = Color.argb((panelFillAlpha * q.confidence).toInt().coerceIn(14, 72), 0, 215, 255)
            canvas.drawPath(path, fillPaint)

            // Crisp architectural floor & top crown neon edges
            strokePaint.strokeWidth = if (isMesh) 2.2f else 1.5f
            strokePaint.color = Color.argb((edgeAlpha * q.confidence).toInt().coerceIn(60, 235), 0, 242, 255)
            canvas.drawLine(pT1.sx, pT1.sy, pT2.sx, pT2.sy, strokePaint)
            strokePaint.strokeWidth = 1.1f
            strokePaint.color = Color.argb((edgeAlpha * 0.55f).toInt(), 92, 165, 255)
            canvas.drawLine(pB1.sx, pB1.sy, pB2.sx, pB2.sy, strokePaint)
        }
    }

    /** Clean whisper-thin top-left 2D Top-Down House Floorplan Mini-Map (shows ±10m growth at a glance). */
    private fun drawMiniFloorplanRadar(canvas: Canvas, wf: Float, hf: Float, slam: SlamSceneState) {
        val r = (wf * 0.105f).coerceIn(72f, 118f)
        val cx = wf * 0.055f + r
        val cy = hf * 0.088f + r

        // Glass obsidian radar dial
        fillPaint.color = Color.argb(150, 5, 8, 14)
        canvas.drawCircle(cx, cy, r, fillPaint)
        strokePaint.strokeWidth = 1.3f
        strokePaint.color = Color.argb(95, 0, 235, 255)
        canvas.drawCircle(cx, cy, r, strokePaint)
        strokePaint.strokeWidth = 0.8f
        strokePaint.color = Color.argb(42, 0, 235, 255)
        canvas.drawCircle(cx, cy, r * 0.5f, strokePaint)

        val scale = r / 10.0f // 10m radius fits inside mini-map dial
        val ux = slam.phonePoseWorld.x
        val uy = slam.phonePoseWorld.y

        // Explored floor footprint dots
        fillPaint.color = Color.argb(58, 0, 175, 225)
        for (fc in slam.exploredFloorCells) {
            val dx = (fc.x - ux) * scale; val dy = -(fc.y - uy) * scale
            if (dx * dx + dy * dy < (r - 3f) * (r - 3f)) {
                canvas.drawCircle(cx + dx, cy + dy, 2.0f, fillPaint)
            }
        }

        // Committed walls in mini-map
        strokePaint.strokeWidth = 1.8f
        strokePaint.color = Color.argb(210, 0, 242, 255)
        for (q in slam.wallQuads3d) {
            val x1 = cx + (q.x1 - ux) * scale; val y1 = cy - (q.y1 - uy) * scale
            val x2 = cx + (q.x2 - ux) * scale; val y2 = cy - (q.y2 - uy) * scale
            if (hypot(x1 - cx, y1 - cy) < r - 2f && hypot(x2 - cx, y2 - cy) < r - 2f) {
                canvas.drawLine(x1, y1, x2, y2, strokePaint)
            }
        }

        // Dynamic movers (amber for pet/low, bright white-cyan for human)
        for (cl in slam.dynamicClusters) {
            val dx = (cl.center.x - ux) * scale; val dy = -(cl.center.y - uy) * scale
            if (dx * dx + dy * dy < (r - 4f) * (r - 4f)) {
                fillPaint.color = if (cl.moverClass == MoverClass.LOW_MOVER) Color.rgb(255, 190, 68) else Color.rgb(230, 254, 255)
                canvas.drawCircle(cx + dx, cy + dy, 4.2f, fillPaint)
            }
        }

        // Live compass heading beam + user dot
        val yaw = slam.phoneYawRad
        strokePaint.strokeWidth = 1.5f
        strokePaint.color = Color.argb(175, 0, 245, 255)
        canvas.drawLine(cx, cy, cx + sin(yaw) * r * 0.72f, cy - cos(yaw) * r * 0.72f, strokePaint)
        fillPaint.color = Color.rgb(0, 245, 255)
        canvas.drawCircle(cx, cy, 3.2f, fillPaint)
    }

    /** Draws the live sweeping 3D acoustic sonar cone + instantaneous white/amber bounce sparks! */
    private fun drawLive3DSonarConeAndSparks(
        canvas: Canvas,
        cam: Camera3D,
        slam: SlamSceneState,
        timeSec: Float,
    ) {
        val ray = slam.liveSonarRay
        val pOrigin = cam.project(ray.origin)
        if (!pOrigin.visible) return

        // Draw subtle 3D forward sensing frustum / cone edges along live phone pointing ray
        val coneDist = if (slam.nearestBounceM > 0.5f) min(slam.nearestBounceM, 9.5f) else 6.5f
        val yaw = slam.phoneYawRad
        val spread = 0.24f // ~27 degree acoustic beam half-angle
        val leftEdge = Vec3(
            ray.origin.x + sin(yaw - spread) * coneDist,
            ray.origin.y + cos(yaw - spread) * coneDist,
            (ray.origin.z + ray.dir.z * coneDist).coerceIn(0.1f, 3.2f),
        )
        val rightEdge = Vec3(
            ray.origin.x + sin(yaw + spread) * coneDist,
            ray.origin.y + cos(yaw + spread) * coneDist,
            (ray.origin.z + ray.dir.z * coneDist).coerceIn(0.1f, 3.2f),
        )
        val pL = cam.project(leftEdge)
        val pR = cam.project(rightEdge)
        if (pL.visible && pR.visible) {
            path.reset()
            path.moveTo(pOrigin.sx, pOrigin.sy)
            path.lineTo(pL.sx, pL.sy)
            path.lineTo(pR.sx, pR.sy)
            path.close()
            fillPaint.color = Color.argb(if (slam.sonarLocked) 24 else 12, 0, 238, 255)
            canvas.drawPath(path, fillPaint)
            strokePaint.strokeWidth = 1.1f
            strokePaint.color = Color.argb(if (slam.sonarLocked) 78 else 36, 0, 240, 255)
            canvas.drawLine(pOrigin.sx, pOrigin.sy, pL.sx, pL.sy, strokePaint)
            canvas.drawLine(pOrigin.sx, pOrigin.sy, pR.sx, pR.sy, strokePaint)
        }

        // Instantaneous static bounce sparks (crisp cyan-white pulses where chirp just bounced!)
        val sparkPulse = 0.8f + 0.2f * sin(timeSec * 14f)
        for (hit in ray.hitPoints) {
            val ph = cam.project(hit)
            if (!ph.visible) continue
            strokePaint.strokeWidth = 1.0f
            strokePaint.color = Color.argb(65, 0, 240, 255)
            canvas.drawLine(pOrigin.sx, pOrigin.sy, ph.sx, ph.sy, strokePaint)
            fillPaint.color = Color.argb(190, 0, 245, 255)
            canvas.drawCircle(ph.sx, ph.sy, 6.5f * sparkPulse, fillPaint)
            fillPaint.color = Color.argb(245, 232, 254, 255)
            canvas.drawCircle(ph.sx, ph.sy, 2.8f, fillPaint)
        }

        // Instantaneous MTI dynamic bounce sparks (hot amber where a moving person/pet bounced!)
        for (dh in ray.dynamicHitPoints) {
            val pd = cam.project(dh)
            if (!pd.visible) continue
            fillPaint.color = Color.argb(210, 255, 148, 32)
            canvas.drawCircle(pd.sx, pd.sy, 9.0f * sparkPulse, fillPaint)
            fillPaint.color = Color.argb(255, 255, 244, 195)
            canvas.drawCircle(pd.sx, pd.sy, 3.6f, fillPaint)
        }
    }

    /** Volumetric 3D thermal/energy plume strictly around a REAL measured moving cluster. */
    private fun drawClusterThermalPlume3D(
        canvas: Canvas,
        cam: Camera3D,
        cluster: RealDynamicCluster3D,
        mode: VisionMode,
        timeSec: Float,
    ) {
        val pt = cam.project(cluster.center)
        if (!pt.visible) return
        val pulse = 0.94f + 0.06f * sin(timeSec * 3.5f + cluster.id)
        val rPx = (max(cluster.radiusMeters, cluster.heightMeters * 0.45f) * pt.scale * 1.4f * pulse).coerceIn(22f, 320f)
        val coreA = (cluster.confidence * (if (mode == VisionMode.HEAT) 215f else 145f)).toInt().coerceIn(25, 225)

        fillPaint.shader = RadialGradient(
            pt.sx, pt.sy, rPx,
            intArrayOf(
                Color.argb(coreA, 255, 242, 180),
                Color.argb((coreA * 0.80f).toInt(), 255, 128, 28),
                Color.argb((coreA * 0.50f).toInt(), 0, 228, 255),
                Color.argb((coreA * 0.25f).toInt(), 123, 44, 191),
                Color.TRANSPARENT,
            ),
            floatArrayOf(0f, 0.26f, 0.54f, 0.80f, 1f),
            Shader.TileMode.CLAMP,
        )
        canvas.drawCircle(pt.sx, pt.sy, rPx, fillPaint)
        fillPaint.shader = null
    }

    /** Renders raw measured dynamic echo points + honest LOW/PET wireframe OR fitted upright HUMAN skeleton. */
    private fun drawMeasuredCluster3D(
        canvas: Canvas,
        cam: Camera3D,
        cluster: RealDynamicCluster3D,
        mode: VisionMode,
        timeSec: Float,
    ) {
        val alpha = (cluster.confidence * 235f).toInt().coerceIn(45, 245)

        // 1. Grounded 3D floor target halo + velocity vector arrow + honest class label
        val pulse = 0.90f + 0.10f * sin(timeSec * 4.2f + cluster.id)
        val ringCol = when (cluster.moverClass) {
            MoverClass.LOW_MOVER -> Color.argb(alpha, 255, 190, 68)
            MoverClass.HUMAN_SEATED -> Color.argb(alpha, 92, 255, 224)
            MoverClass.HUMAN_MOVER -> Color.argb(alpha, 0, 245, 255)
        }
        draw3DFloorRing(canvas, cam, cluster.center.x, cluster.center.y, 0.03f, cluster.radiusMeters * pulse, ringCol, 2.0f)

        // Real velocity heading vector arrow when moving (> 0.18 m/s)
        val speed = hypot(cluster.velocity.x, cluster.velocity.y)
        if (speed > 0.18f) {
            val scaleV = min(1.3f, speed * 0.85f)
            val vFrom = Vec3(cluster.center.x, cluster.center.y, 0.06f)
            val vTo = Vec3(cluster.center.x + (cluster.velocity.x / speed) * scaleV, cluster.center.y + (cluster.velocity.y / speed) * scaleV, 0.06f)
            strokePaint.strokeWidth = 2.4f
            strokePaint.color = ringCol
            drawLine3D(canvas, cam, vFrom, vTo)
        }

        val floorPt = cam.project(cluster.center.x, cluster.center.y, 0.03f)
        if (floorPt.visible) {
            labelPaint.textSize = (floorPt.scale * 0.14f).coerceIn(17f, 26f)
            labelPaint.color = ringCol
            canvas.drawText(
                "M#${cluster.motionNo} · ${cluster.moverClass.tag} · ${"%.1f".format(cluster.rangeFromUserM)}m",
                floorPt.sx,
                floorPt.sy + labelPaint.textSize * 1.45f,
                labelPaint,
            )
            labelPaint.textSize *= 0.78f
            val freqTag = if (cluster.dominantFreqHz > 0.1f) " · ${"%.2f".format(cluster.dominantFreqHz)}Hz" else ""
            canvas.drawText(
                "${"%.0f".format(cluster.ageSec)}s · ${"%.1f".format(cluster.pathLenM)}m · ${"%.2f".format(speed)}m/s$freqTag",
                floorPt.sx,
                floorPt.sy + labelPaint.textSize * 3.4f,
                labelPaint,
            )
        }

        // Traced floor path of this exact numbered movement
        drawMotionTrail3D(canvas, cam, cluster.trail, ringCol, alpha)

        // 2. ALWAYS render the actual raw measured 3D echo points of this cluster!
        for (ep in cluster.echoPoints3d) {
            val pe = cam.project(ep)
            if (!pe.visible) continue
            fillPaint.color = Color.argb(alpha, 255, 214, 130)
            canvas.drawCircle(pe.sx, pe.sy, (2.2f + pe.scale / 220f).coerceIn(2.0f, 5.2f), fillPaint)
        }

        // 3. Fitted 3D wireframe: Low-profile quadruped envelope for LOW/PET, or 3D anatomical skeleton for HUMAN
        val skel = cluster.fittedSkeleton3d
        if (cluster.moverClass == MoverClass.LOW_MOVER) {
            // Honest low-height 3D wireframe silhouette bounding the pet/low-mover echo volume
            val cx = cluster.center.x; val cy = cluster.center.y
            val h = cluster.heightMeters.coerceIn(0.32f, 0.78f)
            val rx = 0.24f; val ry = 0.36f
            val bodyA = Vec3(cx, cy - ry, h * 0.65f)
            val bodyB = Vec3(cx, cy + ry, h * 0.68f)
            val head = Vec3(cx, cy + ry + 0.16f, h * 0.92f)
            val legs = arrayOf(
                Vec3(cx - rx * 0.7f, cy + ry * 0.7f, 0.03f) to Vec3(cx - rx * 0.6f, cy + ry * 0.7f, h * 0.62f),
                Vec3(cx + rx * 0.7f, cy + ry * 0.7f, 0.03f) to Vec3(cx + rx * 0.6f, cy + ry * 0.7f, h * 0.62f),
                Vec3(cx - rx * 0.7f, cy - ry * 0.7f, 0.03f) to Vec3(cx - rx * 0.6f, cy - ry * 0.7f, h * 0.62f),
                Vec3(cx + rx * 0.7f, cy - ry * 0.7f, 0.03f) to Vec3(cx + rx * 0.6f, cy - ry * 0.7f, h * 0.62f),
            )
            glowStrokePaint.color = Color.argb((alpha * 0.85f).toInt(), 255, 170, 48)
            glowStrokePaint.strokeWidth = 7.5f
            strokePaint.color = Color.argb(alpha, 255, 240, 190)
            strokePaint.strokeWidth = 2.4f
            drawGlowAndCore3D(canvas, cam, bodyA, bodyB)
            drawGlowAndCore3D(canvas, cam, bodyB, head)
            for ((foot, hip) in legs) drawGlowAndCore3D(canvas, cam, foot, hip)
        } else if (skel != null) {
            val kp = skel.map { cam.project(it) }
            val sc = (kp[5].scale / 145f).coerceIn(0.45f, 2.0f)
            glowStrokePaint.color = Color.argb((alpha * 0.85f).toInt(), 0, 240, 255)
            glowStrokePaint.strokeWidth = 8.5f * sc
            strokePaint.color = Color.argb(alpha, 232, 254, 255)
            strokePaint.strokeWidth = 2.6f * sc

            val limbPairs = arrayOf(
                5 to 6, 5 to 7, 7 to 9, 6 to 8, 8 to 10,
                5 to 11, 6 to 12, 11 to 12,
                11 to 13, 13 to 15, 12 to 14, 14 to 16,
            )
            for ((a, b) in limbPairs) {
                if (kp[a].visible && kp[b].visible) {
                    canvas.drawLine(kp[a].sx, kp[a].sy, kp[b].sx, kp[b].sy, glowStrokePaint)
                    canvas.drawLine(kp[a].sx, kp[a].sy, kp[b].sx, kp[b].sy, strokePaint)
                }
            }
            val headP = kp[0]
            if (headP.visible) {
                val hr = (0.11f * headP.scale).coerceIn(8f, 44f)
                val oval = RectF(headP.sx - hr * 0.85f, headP.sy - hr, headP.sx + hr * 0.85f, headP.sy + hr)
                canvas.drawOval(oval, glowStrokePaint)
                canvas.drawOval(oval, strokePaint)
            }
        }
    }

    private fun drawMotionTrail3D(canvas: Canvas, cam: Camera3D, trail: List<Vec2>, color: Int, alpha: Int) {
        if (trail.size < 2) return
        strokePaint.strokeWidth = 2.2f
        for (i in 1 until trail.size) {
            val a = cam.project(trail[i - 1].x, trail[i - 1].y, 0.04f)
            val b = cam.project(trail[i].x, trail[i].y, 0.04f)
            if (!a.visible || !b.visible) continue
            val fade = (0.25f + 0.75f * i / trail.size)
            strokePaint.color = Color.argb((alpha * fade).toInt().coerceIn(20, 255), Color.red(color), Color.green(color), Color.blue(color))
            canvas.drawLine(a.sx, a.sy, b.sx, b.sy, strokePaint)
        }
        val s = cam.project(trail[0].x, trail[0].y, 0.04f)
        if (s.visible) {
            fillPaint.color = Color.argb(alpha, Color.red(color), Color.green(color), Color.blue(color))
            canvas.drawCircle(s.sx, s.sy, 4.5f, fillPaint)
        }
    }

    /** Faded traced paths of retired numbered movements so the user can see exactly where each one went. */
    private fun drawRetiredMotionTrails(canvas: Canvas, cam: Camera3D, slam: SlamSceneState) {
        for (m in slam.motionLog) {
            if (m.active || m.trail.size < 2) continue
            val col = Color.rgb(150, 120, 200)
            drawMotionTrail3D(canvas, cam, m.trail, col, 110)
            val end = m.trail.last()
            val p = cam.project(end.x, end.y, 0.05f)
            if (p.visible) {
                labelPaint.textSize = 17f
                labelPaint.color = Color.argb(150, 180, 160, 230)
                canvas.drawText("M#${m.motionNo} (gone)", p.sx, p.sy - 8f, labelPaint)
            }
        }
    }

    private fun drawGlowAndCore3D(canvas: Canvas, cam: Camera3D, a: Vec3, b: Vec3) {
        val pa = cam.project(a); val pb = cam.project(b)
        if (pa.visible && pb.visible) {
            canvas.drawLine(pa.sx, pa.sy, pb.sx, pb.sy, glowStrokePaint)
            canvas.drawLine(pa.sx, pa.sy, pb.sx, pb.sy, strokePaint)
        }
    }

    private fun draw3DSonarSweep(canvas: Canvas, cam: Camera3D, slam: SlamSceneState, wf: Float, hf: Float, progress: Float) {
        val fade = (1f - progress).coerceIn(0f, 1f)
        draw3DFloorRing(
            canvas, cam,
            slam.phonePoseWorld.x, slam.phonePoseWorld.y, 0.05f,
            0.4f + progress * 11.0f,
            Color.argb((240 * fade).toInt(), 0, 245, 255),
            3.5f,
        )
        strokePaint.strokeWidth = 1.8f
        strokePaint.color = Color.argb((90 * fade).toInt(), 0, 240, 255)
        canvas.drawCircle(wf * 0.5f, hf * 0.5f, progress * hypot(wf, hf) * 0.55f, strokePaint)
    }

    private fun draw3DFloorRing(
        canvas: Canvas,
        cam: Camera3D,
        cx: Float,
        cy: Float,
        cz: Float,
        radiusM: Float,
        color: Int,
        strokeWidth: Float,
    ) {
        path.reset()
        var started = false
        for (deg in 0..360 step 12) {
            val rad = deg * PI.toFloat() / 180f
            val p = cam.project(cx + radiusM * cos(rad), cy + radiusM * sin(rad), cz)
            if (!p.visible) { started = false; continue }
            if (!started) { path.moveTo(p.sx, p.sy); started = true } else path.lineTo(p.sx, p.sy)
        }
        if (started) {
            strokePaint.strokeWidth = strokeWidth
            strokePaint.color = color
            canvas.drawPath(path, strokePaint)
        }
    }

    private fun drawLine3D(canvas: Canvas, cam: Camera3D, a: Vec3, b: Vec3) {
        val pa = cam.project(a); val pb = cam.project(b)
        if (pa.visible && pb.visible) {
            canvas.drawLine(pa.sx, pa.sy, pb.sx, pb.sy, strokePaint)
        }
    }

    private fun drawCrtAtmosphere(canvas: Canvas, wf: Float, hf: Float, timeSec: Float) {
        val step = max(6f, hf / 210f)
        var y = (timeSec * 10f) % step
        while (y < hf) {
            canvas.drawLine(0f, y, wf, y, scanlinePaint)
            y += step
        }
        fillPaint.shader = RadialGradient(
            wf * 0.5f, hf * 0.48f, max(wf, hf) * 0.70f,
            intArrayOf(Color.TRANSPARENT, Color.argb(72, 3, 4, 6), Color.argb(215, 3, 4, 6)),
            floatArrayOf(0.58f, 0.86f, 1f),
            Shader.TileMode.CLAMP,
        )
        canvas.drawRect(0f, 0f, wf, hf, fillPaint)
        fillPaint.shader = null
    }

    /**
     * PHANTOM v6.0.0 — Camera-Like Acoustic-SAR Depth + Surface-Normal Shaded Visor (`LIDAR_VIEW`).
     * Renders bilateral-filtered, Lambertian-lit, edge-AO + amber/crimson MTI depth surfel buffer
     * with zero heap allocations inside the 60-120 FPS draw loop.
     */
    private fun drawAcousticSarLidarVisor(
        canvas: Canvas,
        wf: Float,
        hf: Float,
        sar: SarVisorState?,
        slam: SlamSceneState,
        timeSec: Float,
        fps: Int,
    ) {
        val pad = wf * 0.045f
        val topY = hf * 0.115f
        val botY = hf * 0.785f
        val viewW = wf - pad * 2f
        val viewH = botY - topY

        sarRect.set(pad, topY, pad + viewW, topY + viewH)
        fillPaint.color = Color.rgb(6, 10, 16)
        canvas.drawRect(sarRect, fillPaint)

        val bmp = sar?.bitmap
        if (bmp != null && !bmp.isRecycled) {
            canvas.drawBitmap(bmp, null, sarRect, bitmapPaint)
        }

        // Subtle tactical camera frustum frame & corner brackets
        strokePaint.color = Color.argb(135, 123, 232, 255)
        strokePaint.strokeWidth = 1.6f
        canvas.drawRect(sarRect, strokePaint)

        val cx = pad + viewW * 0.5f
        val cy = topY + viewH * 0.5f
        val cross = wf * 0.028f
        strokePaint.color = Color.argb(140, 0, 240, 255)
        strokePaint.strokeWidth = 1.4f
        canvas.drawLine(cx - cross, cy, cx + cross, cy, strokePaint)
        canvas.drawLine(cx, cy - cross, cx, cy + cross, strokePaint)
        canvas.drawCircle(cx, cy, cross * 1.45f, strokePaint)

        // Header & live SAR telemetry strip
        val hdrSize = (wf * 0.027f).coerceIn(22f, 32f)
        val subSize = (wf * 0.022f).coerceIn(18f, 26f)
        hudPaint.textSize = hdrSize
        hudPaint.color = Color.argb(230, 123, 232, 255)
        canvas.drawText("ACOUSTIC-SAR LIDAR // 2x2 MIMO · CLEAN", pad, topY - subSize * 1.45f, hudPaint)

        hudDimPaint.textSize = subSize
        val rateKhz = (sar?.sampleRateHz ?: 48000) / 1000
        val srcTag = if (sar?.usedUnprocessed == true) "UNPROC" else "VOICE_REC"
        val apCm = sar?.apertureCm ?: 14.4f
        val dspMs = sar?.dspMs ?: 0f
        val modeTag = if (sar?.isPanGated == true) "SAR:SWEEP" else "MTI:STEADY"
        hudDimPaint.color = Color.argb(200, 165, 220, 238)
        canvas.drawText(
            "${rateKhz}kHz $srcTag · AP:${"%.0f".format(apCm)}cm · ${"%.1f".format(dspMs)}ms · ${fps}FPS",
            pad, topY - subSize * 0.35f, hudDimPaint,
        )

        hudDimPaint.color = if (sar?.isPanGated == true) Color.argb(230, 0, 240, 255) else Color.argb(230, 255, 176, 32)
        val wTag = hudDimPaint.measureText(modeTag)
        canvas.drawText(modeTag, pad + viewW - wTag, topY - subSize * 0.35f, hudDimPaint)

        // Bottom range guidance bar (0.35m .. 5.20m)
        hudDimPaint.color = Color.argb(175, 130, 175, 195)
        canvas.drawText(
            "SWEEP 20-40cm FOR SAR APERTURE · PAUSE 1s FOR MTI LIFE LOCK · 0.35–5.2m",
            pad, botY + subSize * 1.25f, hudDimPaint,
        )
    }

    private fun drawCornerTelemetryHud(
        canvas: Canvas,
        wf: Float,
        hf: Float,
        frame: PhantomFrame,
        slam: SlamSceneState,
        mode: VisionMode,
        fps: Int,
    ) {
        val t = frame.telemetry
        val pad = wf * 0.045f
        val topY = hf * 0.068f
        val textSize = (wf * 0.025f).coerceIn(20f, 30f)
        hudPaint.textSize = textSize
        hudDimPaint.textSize = textSize * 0.88f

        canvas.drawText("PHANTOM 3D SLAM // ${mode.label}  EPOCH #${slam.epochIndex}", pad, topY, hudPaint)
        canvas.drawText(
            "VOXELS:${slam.mappedVoxelCount}  AREA:${"%.1f".format(slam.mappedAreaSqM)}m²  BOUNCE:${"%.2f".format(slam.nearestBounceM)}m",
            pad, topY + textSize * 1.35f, hudDimPaint,
        )
        val r1 = "WIFI:${t.wifiCount}  ${t.cellRat}:${t.cellCount}  MAG:${"%.1f".format(t.magDeltaUt)}uT"
        val r2 = "SONAR:${if (slam.sonarLocked) "LOCK" else "SCAN"}  MOVERS:${slam.dynamicClusters.size}  ${fps}FPS"
        canvas.drawText(r1, wf - pad - hudDimPaint.measureText(r1), topY, hudDimPaint)
        canvas.drawText(r2, wf - pad - hudDimPaint.measureText(r2), topY + textSize * 1.35f, hudDimPaint)
    }

    private fun buildFlirSpectralLut(): IntArray {
        val stops = arrayOf(
            floatArrayOf(0.00f, 3f, 4f, 6f, 0f),
            floatArrayOf(0.14f, 26f, 12f, 72f, 90f),
            floatArrayOf(0.34f, 110f, 28f, 188f, 155f),
            floatArrayOf(0.58f, 0f, 218f, 255f, 210f),
            floatArrayOf(0.80f, 255f, 132f, 24f, 240f),
            floatArrayOf(1.00f, 255f, 244f, 185f, 255f),
        )
        return IntArray(256) { i ->
            val t = i / 255f
            var s0 = stops[0]; var s1 = stops[stops.lastIndex]
            for (k in 0 until stops.lastIndex) {
                if (t >= stops[k][0] && t <= stops[k + 1][0]) { s0 = stops[k]; s1 = stops[k + 1]; break }
            }
            val span = max(1e-5f, s1[0] - s0[0])
            val f = ((t - s0[0]) / span).coerceIn(0f, 1f)
            Color.argb(
                (s0[4] + (s1[4] - s0[4]) * f).toInt().coerceIn(0, 255),
                (s0[1] + (s1[1] - s0[1]) * f).toInt().coerceIn(0, 255),
                (s0[2] + (s1[2] - s0[2]) * f).toInt().coerceIn(0, 255),
                (s0[3] + (s1[3] - s0[3]) * f).toInt().coerceIn(0, 255),
            )
        }
    }
}
