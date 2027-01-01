package com.phantom.rfvision.dsp

import com.phantom.rfvision.sensor.AcousticSonarSnapshot
import com.phantom.rfvision.sensor.SonarPowerMode
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

data class VoxelCell3D(
    val x: Float,
    val y: Float,
    val z: Float,
    val occupancy: Float,
    val kind: VoxelKind,
)

enum class VoxelKind {
    FLOOR,
    FURNITURE,
    WALL_STRUCTURE,
    CEILING,
    MAGNETIC_METAL,
}

data class WallQuad3D(
    val x1: Float, val y1: Float,
    val x2: Float, val y2: Float,
    val zBot: Float, val zTop: Float,
    val confidence: Float,
)

data class DoorwayPortal3D(
    val x: Float,
    val y: Float,
    val widthM: Float,
    val yawRad: Float,
)

enum class MoverClass(val tag: String) {
    LOW_MOVER("PET / LOW"),
    HUMAN_SEATED("HUMAN · SEATED"),
    HUMAN_MOVER("HUMAN"),
}

data class RealDynamicCluster3D(
    val id: Int,
    val center: Vec3,
    val radiusMeters: Float,
    val heightMeters: Float,
    val rangeFromUserM: Float,
    val velocity: Vec2,
    val confidence: Float,
    val moverClass: MoverClass,
    val echoPoints3d: List<Vec3>,
    val fittedSkeleton3d: List<Vec3>?, // Always null: zero fake stick figures
    val motionNo: Int = id,
    val trail: List<Vec2> = emptyList(),
    val ageSec: Float = 0f,
    val pathLenM: Float = 0f,
    val dominantFreqHz: Float = 0f,
)

data class MotionLogEntry(
    val motionNo: Int,
    val moverClass: MoverClass,
    val firstSeenMs: Long,
    val lastSeenMs: Long,
    val pathLenM: Float,
    val peakSpeedMps: Float,
    val active: Boolean,
    val trail: List<Vec2>,
)

data class LiveSonarRay3D(
    val origin: Vec3,
    val dir: Vec3,
    val hitPoints: List<Vec3>,
    val dynamicHitPoints: List<Vec3>,
)

data class SlamSceneState(
    val epochIndex: Int = 0,
    val epochProgress: Float = 0f,
    val justCommittedEpoch: Boolean = false,
    val phonePoseWorld: Vec3 = Vec3(0f, 0f, 1.20f),
    val phoneYawRad: Float = 0f,
    val phonePitchRad: Float = 0f,
    val committedVoxels: List<VoxelCell3D> = emptyList(),
    val wallQuads3d: List<WallQuad3D> = emptyList(),
    val doorways3d: List<DoorwayPortal3D> = emptyList(),
    val exploredFloorCells: List<Vec2> = emptyList(),
    val walkPath3d: List<Vec3> = emptyList(),
    val dynamicClusters: List<RealDynamicCluster3D> = emptyList(),
    val liveSonarRay: LiveSonarRay3D = LiveSonarRay3D(Vec3(0f, 0f, 1.20f), Vec3(0f, 1f, 0f), emptyList(), emptyList()),
    val mappedAreaSqM: Float = 0f,
    val mappedVoxelCount: Int = 0,
    val furnitureVoxelCount: Int = 0,
    val sonarActive: Boolean = false,
    val sonarStereo: Boolean = false,
    val sonarLocked: Boolean = false,
    val sonarPowerMode: SonarPowerMode = SonarPowerMode.MAX,
    val sonarPulsesTotal: Long = 0L,
    val nearestBounceM: Float = 0f,
    val peakSnrDb: Float = 0f,
    val ambientDb: Float = -65f,
    val audibleMotionEnergy: Float = 0f,
    val seismicSurfaceMode: String = "HANDHELD",
    val seismicVibration: Float = 0f,
    val activeSensorsCount: Int = 0,
    val lightLux: Float = 0f,
    val baroAltDeltaM: Float = 0f,
    val capSenseNear: Boolean = false,
    val stepCount: Int = 0,
    val mtiStabilized: Boolean = true,
    val rangeProfile64: FloatArray = FloatArray(64),
    val mtiProfile64: FloatArray = FloatArray(64),
    val waterfallRange32x64: FloatArray = FloatArray(32 * 64),
    val waterfallMti32x64: FloatArray = FloatArray(32 * 64),
    val motionLog: List<MotionLogEntry> = emptyList(),
    val totalMotions: Int = 0,
)

class Progressive3DSlamEngine {

    companion object {
        const val NX = 120
        const val NY = 120
        const val NZ = 24
        const val VOXEL_M = 0.25f
        const val HALF_EXTENT = 15.0f
        const val EPOCH_MS = 4000L
        const val MAX_LIFE_TRACKS = 5
    }

    private val logOdds = FloatArray(NX * NY * NZ)
    private val kindFlags = ByteArray(NX * NY * NZ)
    private val exploredFloor = BooleanArray(NX * NY)
    private val walkTrail = ArrayList<Vec3>(260)

    private data class DynamicEchoHit(val pos: Vec3, val energy: Float, val freqHz: Float, val timeMs: Long)
    private val dynamicEchoBuffer = ArrayList<DynamicEchoHit>(320)

    private var committedVoxels: List<VoxelCell3D> = emptyList()
    private var committedWallQuads: List<WallQuad3D> = emptyList()
    private var committedDoorways: List<DoorwayPortal3D> = emptyList()
    private var committedExploredFloor: List<Vec2> = emptyList()
    private var furnitureCount: Int = 0
    private var mappedAreaSqM: Float = 0f

    private class ClusterTrack(
        val id: Int,
        var x: Float, var y: Float, var z: Float,
        var vx: Float = 0f, var vy: Float = 0f,
        var height: Float = 0.9f,
        var confidence: Float = 0.45f,
        var dominantFreqHz: Float = 0f,
        var lastHitMs: Long = 0L,
        val points: ArrayList<Vec3> = ArrayList(32),
        val firstSeenMs: Long = 0L,
        var hits: Int = 1,
        var motionNo: Int = 0,
        val trail: ArrayList<Vec2> = ArrayList(120),
        var pathLen: Float = 0f,
        var peakSpeed: Float = 0f,
        var lastClass: MoverClass = MoverClass.HUMAN_MOVER,
    )

    private val clusterTracks = ArrayList<ClusterTrack>(MAX_LIFE_TRACKS)
    private var nextClusterId = 1
    private var nextMotionNo = 1
    private val retiredMotions = ArrayList<MotionLogEntry>(12)

    private var epochStartMs: Long = System.currentTimeMillis()
    private var epochIndex: Int = 0
    private var lastSonarPulseSeen: Long = -1L
    private var lastUpdateMs: Long = System.currentTimeMillis()

    private var zeroYawRad: Float = 0f
    private var headingZeroed: Boolean = false
    private var smoothYaw: Float = 0f
    private var smoothPitch: Float = 0f

    fun clearMapAndRezero(nowMs: Long = System.currentTimeMillis()) {
        logOdds.fill(0f)
        kindFlags.fill(0)
        exploredFloor.fill(false)
        walkTrail.clear()
        dynamicEchoBuffer.clear()
        clusterTracks.clear()
        retiredMotions.clear()
        nextMotionNo = 1
        committedVoxels = emptyList()
        committedWallQuads = emptyList()
        committedDoorways = emptyList()
        committedExploredFloor = emptyList()
        furnitureCount = 0
        mappedAreaSqM = 0f
        epochIndex = 0
        epochStartMs = nowMs
        headingZeroed = false
    }

    fun saveSparseMap(file: File) {
        try {
            val occupied = ArrayList<Int>(2048)
            for (i in logOdds.indices) if (logOdds[i] >= 0.45f) occupied.add(i)
            val bb = ByteBuffer.allocate(12 + occupied.size * 9).order(ByteOrder.LITTLE_ENDIAN)
            bb.put('P'.code.toByte()); bb.put('M'.code.toByte()); bb.put('5'.code.toByte()); bb.put('0'.code.toByte())
            bb.putInt(epochIndex)
            bb.putInt(occupied.size)
            for (idx in occupied) {
                bb.putInt(idx); bb.putFloat(logOdds[idx]); bb.put(kindFlags[idx])
            }
            file.writeBytes(bb.array())
        } catch (_: Throwable) {}
    }

    fun loadSparseMap(file: File): Boolean {
        return try {
            if (!file.exists()) return false
            val raw = file.readBytes()
            if (raw.size < 12) return false
            val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
            val m0 = bb.get(); val m1 = bb.get(); val m2 = bb.get(); val m3 = bb.get()
            if (m0 != 'P'.code.toByte() || m1 != 'M'.code.toByte() ||
                (m2 != '5'.code.toByte() && m2 != '4'.code.toByte()) || m3 != '0'.code.toByte()
            ) return false
            epochIndex = bb.int
            val count = bb.int.coerceIn(0, 60_000)
            for (k in 0 until count) {
                val idx = bb.int; val lo = bb.float; val fl = bb.get()
                if (idx in logOdds.indices) {
                    logOdds[idx] = lo; kindFlags[idx] = fl
                    exploredFloor[idx % (NX * NY)] = true
                }
            }
            rebuildCommitted3DMesh()
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun update(
        sonar: AcousticSonarSnapshot,
        rfFrame: PhantomFrame,
        imu: ImuMotionSample,
        phoneWorldXY: Vec2,
        stepCount: Int,
        seismicVibration: Float,
        seismicSurfaceMode: String,
        nowMs: Long = System.currentTimeMillis(),
    ): SlamSceneState {
        val dt = ((nowMs - lastUpdateMs).coerceIn(16L, 250L)) / 1000f
        lastUpdateMs = nowMs

        if (!headingZeroed) {
            zeroYawRad = imu.yawRad
            headingZeroed = true
            epochStartMs = nowMs
        }
        val relYaw = wrapAngle(imu.yawRad - zeroYawRad)
        val horizPitch = (imu.pitchRad + (PI / 2.0).toFloat()).coerceIn(-0.95f, 0.95f)
        smoothYaw += 0.28f * wrapAngle(relYaw - smoothYaw)
        smoothPitch += 0.25f * (horizPitch - smoothPitch)

        val phonePos = Vec3(
            phoneWorldXY.x.coerceIn(-13.5f, 13.5f),
            phoneWorldXY.y.coerceIn(-13.5f, 13.5f),
            (1.20f + imu.baroAltitudeDeltaM).coerceIn(0.45f, 5.4f),
        )

        if (walkTrail.isEmpty() || hypot(phonePos.x - walkTrail.last().x, phonePos.y - walkTrail.last().y) >= 0.35f) {
            walkTrail.add(Vec3(phonePos.x, phonePos.y, max(0.05f, phonePos.z - 1.15f)))
            if (walkTrail.size > 260) walkTrail.removeAt(0)
        }

        val cosP = cos(smoothPitch)
        val dir = Vec3(sin(smoothYaw) * cosP, cos(smoothYaw) * cosP, sin(smoothPitch))
        val rightDir = Vec3(cos(smoothYaw), -sin(smoothYaw), 0f)

        val mtiStabilized = imu.gyroMag < 0.36f && imu.linearAccelMag < 0.48f
        val liveHits = ArrayList<Vec3>(6)
        val liveDynHits = ArrayList<Vec3>(6)

        val isNewPulse = sonar.active && sonar.directPathLocked && sonar.pulseCount != lastSonarPulseSeen
        if (isNewPulse) {
            lastSonarPulseSeen = sonar.pulseCount
            val clearDist = if (sonar.nearestWallMeters > 0.42f) min(sonar.nearestWallMeters - 0.22f, 9.5f) else 4.8f
            carveFreeRay(phonePos, dir, clearDist)

            for (peak in sonar.peaks) {
                val r = peak.rangeMeters.coerceIn(0.35f, 9.85f)
                val latSin = sin(peak.lateralAngleRad)
                val latCos = cos(peak.lateralAngleRad)
                val rx = dir.x * latCos + rightDir.x * latSin
                val ry = dir.y * latCos + rightDir.y * latSin
                val rz = dir.z
                val norm = max(1e-4f, sqrt(rx * rx + ry * ry + rz * rz))
                val hit = Vec3(
                    (phonePos.x + (rx / norm) * r).coerceIn(-14.6f, 14.6f),
                    (phonePos.y + (ry / norm) * r).coerceIn(-14.6f, 14.6f),
                    (phonePos.z + (rz / norm) * r).coerceIn(0.08f, 5.75f),
                )

                // Strictly require Doppler MTI + stabilized IMU (removed wasCarvedAir multipath hallucination!)
                if (peak.isDynamicMti && mtiStabilized) {
                    liveDynHits.add(hit)
                    dynamicEchoBuffer.add(DynamicEchoHit(hit, peak.strength, peak.dominantFreqHz, nowMs))
                } else {
                    liveHits.add(hit)
                    depositOccupiedVoxel(hit, weight = 0.78f * peak.strength, isMetal = false)
                }
            }
        }

        if (imu.magDeltaUt > 5.5f && imu.linearAccelMag < 1.5f) {
            val metalPt = Vec3(
                (phonePos.x + dir.x * 1.1f).coerceIn(-14.5f, 14.5f),
                (phonePos.y + dir.y * 1.1f).coerceIn(-14.5f, 14.5f),
                (phonePos.z + dir.z * 0.5f).coerceIn(0.25f, 4.2f),
            )
            depositOccupiedVoxel(metalPt, weight = 0.52f, isMetal = true)
        }

        if (seismicSurfaceMode == "SURFACE COUPLED" && seismicVibration > 0.42f) {
            val seisPt = Vec3(phonePos.x + dir.x * 1.45f, phonePos.y + dir.y * 1.45f, 0.32f)
            dynamicEchoBuffer.add(DynamicEchoHit(seisPt, min(0.85f, seismicVibration), 2.0f, nowMs))
        }

        val dynCutoff = nowMs - 3200L
        dynamicEchoBuffer.removeAll { it.timeMs < dynCutoff }

        val activeClusters = updateDynamicClusters(phonePos, dt, nowMs)

        val elapsedInEpoch = nowMs - epochStartMs
        var justCommitted = false
        if (elapsedInEpoch >= EPOCH_MS) {
            epochIndex++
            epochStartMs = nowMs
            justCommitted = true
            rebuildCommitted3DMesh()
        } else if (epochIndex == 0 && elapsedInEpoch > 1100L && committedVoxels.isEmpty() && isNewPulse) {
            rebuildCommitted3DMesh()
        }

        val epochProgress = ((nowMs - epochStartMs).toFloat() / EPOCH_MS).coerceIn(0f, 1f)
        val totalSensors = imu.activeHardwareSensorsCount +
            (if (sonar.active) 2 else 0) +
            (if (rfFrame.telemetry.wifiCount > 0) 1 else 0) +
            (if (rfFrame.telemetry.cellCount > 0) 1 else 0) +
            (if (rfFrame.telemetry.bleCount > 0) 1 else 0) +
            (if (rfFrame.telemetry.usbOtgMode != "NONE") 1 else 0)

        return SlamSceneState(
            epochIndex = epochIndex,
            epochProgress = epochProgress,
            justCommittedEpoch = justCommitted,
            phonePoseWorld = phonePos,
            phoneYawRad = smoothYaw,
            phonePitchRad = smoothPitch,
            committedVoxels = committedVoxels,
            wallQuads3d = committedWallQuads,
            doorways3d = committedDoorways,
            exploredFloorCells = committedExploredFloor,
            walkPath3d = walkTrail.toList(),
            dynamicClusters = activeClusters,
            motionLog = buildMotionLog(),
            totalMotions = nextMotionNo - 1,
            liveSonarRay = LiveSonarRay3D(phonePos, dir, liveHits, liveDynHits),
            mappedAreaSqM = mappedAreaSqM,
            mappedVoxelCount = committedVoxels.size,
            furnitureVoxelCount = furnitureCount,
            sonarActive = sonar.active,
            sonarStereo = sonar.stereoMic,
            sonarLocked = sonar.directPathLocked,
            sonarPowerMode = sonar.powerMode,
            sonarPulsesTotal = sonar.pulseCount,
            nearestBounceM = sonar.nearestWallMeters,
            peakSnrDb = sonar.peakSnrDb,
            ambientDb = sonar.ambientRmsDb,
            audibleMotionEnergy = sonar.audibleMotionEnergy,
            seismicSurfaceMode = seismicSurfaceMode,
            seismicVibration = seismicVibration,
            activeSensorsCount = totalSensors,
            lightLux = imu.lightLux,
            baroAltDeltaM = imu.baroAltitudeDeltaM,
            capSenseNear = imu.capSenseNear,
            stepCount = stepCount,
            mtiStabilized = mtiStabilized,
            rangeProfile64 = sonar.rangeProfile64,
            mtiProfile64 = sonar.mtiProfile64,
            waterfallRange32x64 = sonar.waterfallRange32x64,
            waterfallMti32x64 = sonar.waterfallMti32x64,
        )
    }

    private fun voxelIndex(ix: Int, iy: Int, iz: Int): Int = (iz * NY + iy) * NX + ix

    private fun worldToGrid(x: Float, y: Float, z: Float): Triple<Int, Int, Int>? {
        val ix = ((x + HALF_EXTENT) / VOXEL_M).toInt()
        val iy = ((y + HALF_EXTENT) / VOXEL_M).toInt()
        val iz = (z / VOXEL_M).toInt()
        if (ix !in 0 until NX || iy !in 0 until NY || iz !in 0 until NZ) return null
        return Triple(ix, iy, iz)
    }

    private fun carveFreeRay(origin: Vec3, dir: Vec3, maxDistM: Float) {
        var d = 0.40f
        while (d < maxDistM) {
            val g = worldToGrid(origin.x + dir.x * d, origin.y + dir.y * d, origin.z + dir.z * d)
            if (g != null) {
                val idx = voxelIndex(g.first, g.second, g.third)
                logOdds[idx] = (logOdds[idx] - 0.14f).coerceIn(-4.0f, 6.0f)
                exploredFloor[g.second * NX + g.first] = true
            }
            d += VOXEL_M
        }
    }

    private fun depositOccupiedVoxel(pt: Vec3, weight: Float, isMetal: Boolean) {
        val g = worldToGrid(pt.x, pt.y, pt.z) ?: return
        val idx = voxelIndex(g.first, g.second, g.third)
        logOdds[idx] = (logOdds[idx] + weight).coerceIn(-4.0f, 6.0f)
        if (isMetal) kindFlags[idx] = 1
        exploredFloor[g.second * NX + g.first] = true
    }

    private fun rebuildCommitted3DMesh() {
        val outVoxels = ArrayList<VoxelCell3D>(1800)
        val colHasWall = BooleanArray(NX * NY)
        val colZTop = FloatArray(NX * NY)
        val colConf = FloatArray(NX * NY)
        var furnCnt = 0

        val exploredPts = ArrayList<Vec2>(650)
        var exploredCount = 0
        for (iy in 0 until NY) {
            for (ix in 0 until NX) {
                if (exploredFloor[iy * NX + ix]) {
                    exploredCount++
                    if ((ix and 1) == 0 && (iy and 1) == 0) {
                        exploredPts.add(Vec2((ix + 0.5f) * VOXEL_M - HALF_EXTENT, (iy + 0.5f) * VOXEL_M - HALF_EXTENT))
                    }
                }
            }
        }
        mappedAreaSqM = exploredCount * (VOXEL_M * VOXEL_M)

        for (iz in 0 until NZ) {
            val wz = (iz + 0.5f) * VOXEL_M
            for (iy in 1 until NY - 1) {
                val wy = (iy + 0.5f) * VOXEL_M - HALF_EXTENT
                for (ix in 1 until NX - 1) {
                    val idx = voxelIndex(ix, iy, iz)
                    val lo = logOdds[idx]
                    if (lo < 0.48f) continue

                    val prob = 1f / (1f + exp(-lo))
                    val wx = (ix + 0.5f) * VOXEL_M - HALF_EXTENT
                    val kind = when {
                        kindFlags[idx].toInt() == 1 -> VoxelKind.MAGNETIC_METAL
                        wz < 0.32f -> VoxelKind.FLOOR
                        wz < 1.05f -> { furnCnt++; VoxelKind.FURNITURE }
                        wz > 2.85f -> VoxelKind.CEILING
                        else -> VoxelKind.WALL_STRUCTURE
                    }
                    outVoxels.add(VoxelCell3D(wx, wy, wz, prob, kind))

                    if (kind == VoxelKind.WALL_STRUCTURE || kind == VoxelKind.MAGNETIC_METAL) {
                        val cIdx = iy * NX + ix
                        colHasWall[cIdx] = true
                        if (wz > colZTop[cIdx]) colZTop[cIdx] = wz
                        if (prob > colConf[cIdx]) colConf[cIdx] = prob
                    }
                }
            }
        }

        val quads = ArrayList<WallQuad3D>(460)
        val offsets = arrayOf(1 to 0, 0 to 1, 1 to 1, -1 to 1, 2 to 0, 0 to 2)
        for (iy in 1 until NY - 2) {
            val wy = (iy + 0.5f) * VOXEL_M - HALF_EXTENT
            for (ix in 1 until NX - 2) {
                val c0 = iy * NX + ix
                if (!colHasWall[c0]) continue
                val wx = (ix + 0.5f) * VOXEL_M - HALF_EXTENT
                val zTop = max(colZTop[c0], 1.45f).coerceAtMost(2.85f)
                for ((dx, dy) in offsets) {
                    val nx = ix + dx; val ny = iy + dy
                    if (nx !in 0 until NX || ny !in 0 until NY) continue
                    val c1 = ny * NX + nx
                    if (!colHasWall[c1]) continue
                    val wx2 = (nx + 0.5f) * VOXEL_M - HALF_EXTENT
                    val wy2 = (ny + 0.5f) * VOXEL_M - HALF_EXTENT
                    val zTop2 = max(colZTop[c1], 1.45f).coerceAtMost(2.85f)
                    quads.add(WallQuad3D(wx, wy, wx2, wy2, 0.04f, 0.5f * (zTop + zTop2), min(colConf[c0], colConf[c1])))
                    if (quads.size >= 460) break
                }
                if (quads.size >= 460) break
            }
            if (quads.size >= 460) break
        }

        furnitureCount = furnCnt
        committedVoxels = if (outVoxels.size > 1800) outVoxels.sortedByDescending { it.occupancy }.take(1800) else outVoxels
        committedWallQuads = quads
        committedDoorways = emptyList()
        committedExploredFloor = exploredPts.take(700)
    }

    private fun updateDynamicClusters(phonePos: Vec3, dt: Float, nowMs: Long): List<RealDynamicCluster3D> {
        val rawClusters = ArrayList<ArrayList<DynamicEchoHit>>(MAX_LIFE_TRACKS)
        for (hit in dynamicEchoBuffer) {
            var placed = false
            for (cl in rawClusters) {
                val c0 = cl[0].pos
                if (hypot(hit.pos.x - c0.x, hit.pos.y - c0.y) < 0.85f) {
                    cl.add(hit); placed = true; break
                }
            }
            if (!placed && rawClusters.size < MAX_LIFE_TRACKS) rawClusters.add(arrayListOf(hit))
        }

        data class ValidCluster(val center: Vec3, val zMax: Float, val conf: Float, val freqHz: Float, val pts: List<Vec3>)

        val valid = rawClusters.filter { it.size >= 4 }.map { cl ->
            var sx = 0f; var sy = 0f; var sz = 0f; var sw = 0f; var sf = 0f; var zMax = 0f
            for (h in cl) {
                sx += h.pos.x * h.energy; sy += h.pos.y * h.energy; sz += h.pos.z * h.energy
                sf += h.freqHz * h.energy; sw += h.energy
                if (h.pos.z > zMax) zMax = h.pos.z
            }
            val invW = 1f / max(sw, 1e-4f)
            val conf = (1f - exp(-sw * 0.42f)).coerceIn(0f, 0.98f)
            ValidCluster(Vec3(sx * invW, sy * invW, sz * invW), max(zMax, sz * invW), conf, sf * invW, cl.map { it.pos })
        }

        for (tr in clusterTracks) {
            tr.x += tr.vx * dt; tr.y += tr.vy * dt
            tr.vx *= 0.90f; tr.vy *= 0.90f
        }

        val matched = HashSet<Int>()
        for (vc in valid) {
            var best: ClusterTrack? = null; var bestD = 1.35f
            for (tr in clusterTracks) {
                if (tr.id in matched) continue
                val d = hypot(tr.x - vc.center.x, tr.y - vc.center.y)
                if (d < bestD) { bestD = d; best = tr }
            }
            if (best != null) {
                val nx = 0.70f * best.x + 0.30f * vc.center.x
                val ny = 0.70f * best.y + 0.30f * vc.center.y
                best.vx = 0.75f * best.vx + 0.25f * ((nx - best.x) / max(dt, 0.02f))
                best.vy = 0.75f * best.vy + 0.25f * ((ny - best.y) / max(dt, 0.02f))
                best.x = nx; best.y = ny; best.z = 0.70f * best.z + 0.30f * vc.center.z
                best.height = 0.75f * best.height + 0.25f * vc.zMax.coerceIn(0.30f, 1.95f)
                best.confidence = 0.68f * best.confidence + 0.32f * vc.conf
                best.dominantFreqHz = 0.70f * best.dominantFreqHz + 0.30f * vc.freqHz
                best.lastHitMs = nowMs
                best.hits++
                best.points.clear(); best.points.addAll(vc.pts.takeLast(28))
                matched.add(best.id)

                if (best.motionNo == 0 && best.hits >= 4 && nowMs - best.firstSeenMs >= 800L) {
                    best.motionNo = nextMotionNo++
                }
                if (best.motionNo > 0) {
                    val last = best.trail.lastOrNull()
                    if (last == null || hypot(best.x - last.x, best.y - last.y) > 0.08f) {
                        if (last != null) best.pathLen += hypot(best.x - last.x, best.y - last.y)
                        best.trail.add(Vec2(best.x, best.y))
                        if (best.trail.size > 120) best.trail.removeAt(0)
                    }
                    best.peakSpeed = max(best.peakSpeed, hypot(best.vx, best.vy))
                }
            } else if (clusterTracks.size < MAX_LIFE_TRACKS && vc.conf > 0.38f) {
                clusterTracks.add(
                    ClusterTrack(
                        id = nextClusterId++, x = vc.center.x, y = vc.center.y, z = vc.center.z,
                        height = vc.zMax.coerceIn(0.30f, 1.95f), confidence = vc.conf * 0.78f,
                        dominantFreqHz = vc.freqHz, lastHitMs = nowMs,
                        points = ArrayList(vc.pts.takeLast(28)), firstSeenMs = nowMs,
                    )
                )
            }
        }

        val iter = clusterTracks.iterator()
        while (iter.hasNext()) {
            val tr = iter.next()
            if (tr.id !in matched) {
                tr.confidence *= 0.85f
                if (tr.confidence < 0.18f || nowMs - tr.lastHitMs > 3000L) {
                    if (tr.motionNo > 0) {
                        retiredMotions.add(
                            MotionLogEntry(
                                motionNo = tr.motionNo, moverClass = tr.lastClass,
                                firstSeenMs = tr.firstSeenMs, lastSeenMs = tr.lastHitMs,
                                pathLenM = tr.pathLen, peakSpeedMps = tr.peakSpeed,
                                active = false, trail = tr.trail.toList(),
                            )
                        )
                        if (retiredMotions.size > 10) retiredMotions.removeAt(0)
                    }
                    iter.remove()
                }
            }
        }

        return clusterTracks.filter { it.confidence >= 0.32f && it.motionNo > 0 }.map { tr ->
            // Frequency + Height classification: detects dogs/cats even when phone is held level!
            val isPetFreq = tr.dominantFreqHz in 0.45f..3.8f && hypot(tr.vx, tr.vy) < 0.45f
            val mClass = when {
                (tr.height < 0.85f && tr.z < 0.75f) || isPetFreq -> MoverClass.LOW_MOVER
                tr.height < 1.35f -> MoverClass.HUMAN_SEATED
                else -> MoverClass.HUMAN_MOVER
            }
            tr.lastClass = mClass
            val distM = hypot(tr.x - phonePos.x, tr.y - phonePos.y)

            RealDynamicCluster3D(
                id = tr.id,
                center = Vec3(tr.x, tr.y, tr.z),
                radiusMeters = if (mClass == MoverClass.LOW_MOVER) 0.32f else 0.42f,
                heightMeters = tr.height,
                rangeFromUserM = distM,
                velocity = Vec2(tr.vx, tr.vy),
                confidence = tr.confidence,
                moverClass = mClass,
                echoPoints3d = tr.points.toList(),
                fittedSkeleton3d = null, // Honest volumetric echo cluster only — zero fake skeletons
                motionNo = tr.motionNo,
                trail = tr.trail.toList(),
                ageSec = (nowMs - tr.firstSeenMs) / 1000f,
                pathLenM = tr.pathLen,
                dominantFreqHz = tr.dominantFreqHz,
            )
        }
    }

    private fun buildMotionLog(): List<MotionLogEntry> {
        val live = clusterTracks.filter { it.motionNo > 0 }.map { tr ->
            MotionLogEntry(
                motionNo = tr.motionNo, moverClass = tr.lastClass,
                firstSeenMs = tr.firstSeenMs, lastSeenMs = tr.lastHitMs,
                pathLenM = tr.pathLen, peakSpeedMps = tr.peakSpeed,
                active = true, trail = tr.trail.toList(),
            )
        }
        return (live + retiredMotions).sortedByDescending { it.motionNo }.take(10)
    }

    private fun wrapAngle(a: Float): Float {
        var r = a
        while (r > PI) r -= (2.0 * PI).toFloat()
        while (r < -PI) r += (2.0 * PI).toFloat()
        return r
    }
}
