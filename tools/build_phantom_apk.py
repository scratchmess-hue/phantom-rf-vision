#!/usr/bin/env python3
"""
PHANTOM // VISIONLESS VISION — Standalone Offline Android 15/16 APK Builder,
JUnit 5 Test Runner, Zero-INTERNET Security Gate, D8 DEX & V1/V2/V3 Signer.

Compiles the exact Jetpack Compose + Material 3 + AGSL + MediaCodec Android Studio
source tree directly on ARM64 Android (or invokes Gradle on desktop/CI).
"""
from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path
from xml.sax.saxutils import escape

TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
ANDROID_ROOT = PROJECT_ROOT / "android-app"
WORKSPACE = PROJECT_ROOT.parent
TOOLCHAIN = WORKSPACE / ".android_toolchain"
TC_KOTLIN = TOOLCHAIN / "kotlin"
TC_DEPS = TOOLCHAIN / "omni_deps"
EXTRA_DEPS_SRC = WORKSPACE / "cert-forge-suite/.deps"
LOCAL_DEPS = PROJECT_ROOT / ".deps"
AAPT2_BIN = "/data/data/com.vscodroid/pc/usr/bin/aapt2"


def ensure_deps() -> list[Path]:
    if not LOCAL_DEPS.exists() or not list(LOCAL_DEPS.glob("*.jar")):
        LOCAL_DEPS.mkdir(parents=True, exist_ok=True)
        src = EXTRA_DEPS_SRC if EXTRA_DEPS_SRC.exists() else (WORKSPACE / "bidesh-nepal/.extra_deps")
        if src.exists():
            for j in src.glob("*.jar"):
                shutil.copy2(j, LOCAL_DEPS / j.name)

    required_omni = [
        "activity-compose.jar",
        "androidx-activity.jar",
        "androidx-core.jar",
        "androidx-fragment.jar",
        "annotation.jar",
        "compose-animation-core.jar",
        "compose-animation.jar",
        "compose-foundation-layout.jar",
        "compose-foundation.jar",
        "compose-material3.jar",
        "compose-runtime-saveable.jar",
        "compose-runtime.jar",
        "compose-ui-geometry.jar",
        "compose-ui-graphics.jar",
        "compose-ui-text.jar",
        "compose-ui-unit.jar",
        "compose-ui.jar",
        "lifecycle-common.jar",
        "lifecycle-runtime.jar",
        "lifecycle-viewmodel.jar",
        "listenablefuture.jar",
        "savedstate.jar",
    ]
    omni_jars = [TC_DEPS / n for n in required_omni if (TC_DEPS / n).exists()]
    extra_jars = sorted(LOCAL_DEPS.glob("*.jar"))
    return omni_jars + extra_jars


def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def generate_phantom_icon(out_path: Path, size: int = 192) -> None:
    """Render OLED pitch-black PHANTOM icon: obsidian square, violet haze, cyan sonar rings & spectral pupil."""
    rows = bytearray()
    cx = cy = (size - 1) / 2.0
    r_corner = size * 0.23
    pad = size * 0.04
    inner_half = size / 2.0 - pad

    for y in range(size):
        rows.append(0)
        dy = y - cy
        for x in range(size):
            dx = x - cx
            qx = abs(dx) - (inner_half - r_corner)
            qy = abs(dy) - (inner_half - r_corner)
            sd_box = math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r_corner
            if sd_box > 1.2:
                rows.extend((0, 0, 0, 0))
                continue

            alpha = 255 if sd_box <= 0 else int(max(0.0, min(1.0, 1.2 - sd_box)) * 255)
            dc = math.hypot(dx, dy)
            r, g, b = 3.0, 4.0, 6.0  # Pitch-black obsidian #030406

            # Soft bruised-violet plasma halo
            halo = math.exp(-((dc / (size * 0.28)) ** 2))
            r += 96.0 * halo
            g += 28.0 * halo
            b += 165.0 * halo

            # Concentric phosphor-cyan sonar rings
            for rr, thick in ((size * 0.34, size * 0.018), (size * 0.22, size * 0.022)):
                if abs(dc - rr) < thick:
                    t = 1.0 - abs(dc - rr) / thick
                    r = r * (1 - t) + 0.0 * t
                    g = g * (1 - t) + 240.0 * t
                    b = b * (1 - t) + 255.0 * t

            # Diagonal radar sweep vector (upper-right)
            ang = math.atan2(dy, dx)
            if abs(ang + 0.72) < 0.075 and size * 0.07 < dc < size * 0.35:
                r, g, b = 0.0, 240.0, 255.0

            # Spectral ghostly core pupil
            if dc < size * 0.095:
                core = 1.0 - dc / (size * 0.095)
                r = min(255.0, 190.0 + 65.0 * core)
                g = min(255.0, 235.0 + 20.0 * core)
                b = 255.0

            # Subtle cyan rim
            if sd_box > -size * 0.022:
                r, g, b = 0.0, 210.0, 240.0

            rows.extend((int(min(255, r)), int(min(255, g)), int(min(255, b)), alpha))

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(rows), 9)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(png)


def _parse_cp_r_fields(data: bytes) -> list[tuple[str, str]]:
    if len(data) < 10 or data[:4] != b"\xca\xfe\xba\xbe":
        return []
    cp_count = struct.unpack(">H", data[8:10])[0]
    pos = 10
    cp: list[tuple | None] = [None] * cp_count
    i = 1
    while i < cp_count:
        tag = data[pos]
        pos += 1
        if tag == 1:
            ln = struct.unpack(">H", data[pos : pos + 2])[0]
            pos += 2
            cp[i] = ("Utf8", data[pos : pos + ln].decode("utf-8", "replace"))
            pos += ln
        elif tag in (3, 4):
            pos += 4
        elif tag in (5, 6):
            pos += 8
            i += 1
        elif tag in (7, 8, 16, 19, 20):
            idx = struct.unpack(">H", data[pos : pos + 2])[0]
            pos += 2
            cp[i] = (tag, idx)
        elif tag in (9, 10, 11, 12, 17, 18):
            a, b = struct.unpack(">HH", data[pos : pos + 4])
            pos += 4
            cp[i] = (tag, a, b)
        elif tag == 15:
            pos += 3
        else:
            break
        i += 1
    out: list[tuple[str, str]] = []
    for item in cp:
        if item and item[0] == 9:
            cls_e = cp[item[1]]
            nat_e = cp[item[2]]
            if cls_e and nat_e and cls_e[0] == 7 and nat_e[0] == 12:
                cls_utf = cp[cls_e[1]]
                fld_utf = cp[nat_e[1]]
                if cls_utf and fld_utf and "/R$" in cls_utf[1]:
                    out.append((cls_utf[1], fld_utf[1]))
    return out


def collect_androidx_r_refs(jars: list[Path]) -> dict[str, dict[str, set[str]]]:
    by_pkg: dict[str, dict[str, set[str]]] = {}
    for j in jars:
        if not j.exists():
            continue
        with zipfile.ZipFile(j) as z:
            for n in z.namelist():
                if not n.endswith(".class"):
                    continue
                for cls, fld in _parse_cp_r_fields(z.read(n)):
                    pkg_path, r_inner = cls.split("/R$", 1)
                    pkg = pkg_path.replace("/", ".")
                    by_pkg.setdefault(pkg, {}).setdefault(r_inner, set()).add(fld)
    return by_pkg


def emit_androidx_xml_resources(by_pkg: dict[str, dict[str, set[str]]], res_values_dir: Path) -> None:
    buckets: dict[str, set[str]] = {k: set() for k in ("string", "id", "bool", "integer", "dimen", "color", "style")}
    for kinds in by_pkg.values():
        for k in buckets:
            buckets[k].update(kinds.get(k, ()))

    lines = ['<?xml version="1.0" encoding="utf-8"?>', "<resources>"]
    for s in sorted(buckets["string"]):
        label = s.replace("m3c_", "").replace("_", " ")
        lines.append(f'    <string name="{escape(s)}" formatted="false">{escape(label)}</string>')
    for i in sorted(buckets["id"]):
        lines.append(f'    <item type="id" name="{escape(i)}" />')
    for b in sorted(buckets["bool"]):
        lines.append(f'    <bool name="{escape(b)}">false</bool>')
    for it in sorted(buckets["integer"]):
        lines.append(f'    <integer name="{escape(it)}">0</integer>')
    for d in sorted(buckets["dimen"]):
        lines.append(f'    <dimen name="{escape(d)}">0dp</dimen>')
    for c in sorted(buckets["color"]):
        lines.append(f'    <color name="{escape(c)}">#FF030406</color>')
    for st in sorted(buckets["style"]):
        lines.append(f'    <style name="{escape(st)}" />')
    lines.append("</resources>")
    res_values_dir.mkdir(parents=True, exist_ok=True)
    (res_values_dir / "androidx_deps.xml").write_text("\n".join(lines), encoding="utf-8")


def fill_missing_r_java_stubs(by_pkg: dict[str, dict[str, set[str]]], gen_dir: Path) -> None:
    for pkg, kinds in by_pkg.items():
        r_java = gen_dir / pkg.replace(".", "/") / "R.java"
        if not r_java.exists():
            continue
        existing = r_java.read_text(encoding="utf-8")
        extra_blocks: list[str] = []
        for kind, fields in sorted(kinds.items()):
            if f"class {kind}" in existing:
                continue
            block = [f"    public static final class {kind} {{"]
            for fld in sorted(fields):
                if kind == "styleable" and "_" not in fld and fld[0].isupper():
                    block.append(f"        public static final int[] {fld} = new int[] {{ 0x01010000 }};")
                else:
                    block.append(f"        public static final int {fld} = 0;")
            block.append("    }")
            extra_blocks.extend(block)
        if extra_blocks:
            idx = existing.rfind("}")
            r_java.write_text(existing[:idx] + "\n" + "\n".join(extra_blocks) + "\n}\n", encoding="utf-8")


def run_aapt2(args: list[str]) -> str:
    res = subprocess.run(["pc-run", AAPT2_BIN, "--", *args], capture_output=True, text=True)
    if res.returncode != 0 or ('"exitCode": 0' not in res.stdout and '"exitCode":0' not in res.stdout):
        raise RuntimeError(f"aapt2 failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}")
    return res.stdout


def audit_zero_internet(manifest_path: Path) -> None:
    import xml.etree.ElementTree as ET
    root = ET.fromstring(manifest_path.read_text(encoding="utf-8"))
    for elem in root.findall("uses-permission"):
        name = elem.attrib.get("{http://schemas.android.com/apk/res/android}name", "")
        if name in ("android.permission.INTERNET", "android.permission.CAMERA"):
            raise RuntimeError(f"SECURITY GATE FAILED: {manifest_path} declares forbidden permission {name}!")


def run_unit_tests() -> None:
    test_root = ANDROID_ROOT / "app/src/test/kotlin"
    test_files = [str(p) for p in test_root.rglob("*.kt")] if test_root.exists() else []
    if not test_files:
        print("[Test] No unit tests found; skipping.", flush=True)
        return

    print(f"[Test] Compiling & running {len(test_files)} JUnit 5 Kotlin test file(s)...", flush=True)
    test_out = ANDROID_ROOT / "app/build/test_out"
    if test_out.exists():
        shutil.rmtree(test_out)
    test_out.mkdir(parents=True)

    dsp_files = [
        str(p) for p in (ANDROID_ROOT / "app/src/main/kotlin/com/phantom/rfvision/dsp").rglob("*.kt")
    ] + [
        str(ANDROID_ROOT / "app/src/main/kotlin/com/phantom/rfvision/sensor/AcousticSonarEngine.kt")
    ]
    compiler_cp = ":".join(
        str(TC_KOTLIN / j)
        for j in ("kotlin-compiler-embeddable.jar", "kotlin-stdlib.jar", "kotlin-reflect.jar", "kotlinx-coroutines-core.jar", "annotations.jar")
    )
    test_jar = test_out / "unit-tests.jar"
    cp = f"{TOOLCHAIN / 'android-35.jar'}:{TC_DEPS / 'androidx-core.jar'}:{TC_KOTLIN / 'kotlin-stdlib.jar'}:{TC_KOTLIN / 'kotlinx-coroutines-core.jar'}:{TC_KOTLIN / 'junit-console.jar'}"
    subprocess.run(
        [
            "java", "-Xmx1024m", "-cp", compiler_cp,
            "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler",
            "-no-stdlib", "-no-reflect", "-jvm-target", "17",
            "-classpath", cp,
            "-d", str(test_jar),
            *dsp_files,
            *test_files,
        ],
        check=True,
    )
    subprocess.run(
        [
            "java", "-jar", str(TC_KOTLIN / "junit-console.jar"),
            "execute",
            "--class-path", f"{test_jar}:{TOOLCHAIN / 'android-35.jar'}:{TC_KOTLIN / 'kotlin-stdlib.jar'}",
            "--scan-class-path", str(test_jar),
        ],
        cwd=str(ANDROID_ROOT),
        check=True,
    )


def assemble_apk(variant: str = "release") -> Path:
    manifest = ANDROID_ROOT / "app/src/main/AndroidManifest.xml"
    audit_zero_internet(manifest)

    deps = ensure_deps()
    by_pkg = collect_androidx_r_refs(deps)

    build_dir = ANDROID_ROOT / "app/build/intermediates/phantom_build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)

    print(f"[PHANTOM] [1/5] Compiling & linking Android resources + trained weights (aapt2, {len(by_pkg)} AndroidX R pkgs)...", flush=True)
    res_stage = build_dir / "res_stage"
    shutil.copytree(ANDROID_ROOT / "app/src/main/res", res_stage)
    generate_phantom_icon(res_stage / "mipmap-xxxhdpi/ic_launcher.png", 192)
    generate_phantom_icon(res_stage / "mipmap-xhdpi/ic_launcher.png", 96)
    emit_androidx_xml_resources(by_pkg, res_stage / "values")

    res_flat = build_dir / "res.zip"
    gen_java = build_dir / "gen_java"
    gen_java.mkdir()
    res_ap = build_dir / "resources.ap_"
    run_aapt2(["compile", "--dir", str(res_stage), "-o", str(res_flat)])

    extra_pkgs_arg = ":".join(sorted(by_pkg.keys()))
    assets_dir = ANDROID_ROOT / "app/src/main/assets"
    staged_manifest = build_dir / "AndroidManifest.xml"
    manifest_text = manifest.read_text(encoding="utf-8")
    if 'package="' not in manifest_text:
        manifest_text = manifest_text.replace(
            "<manifest ",
            '<manifest package="com.phantom.rfvision" ',
            1,
        )
    staged_manifest.write_text(manifest_text, encoding="utf-8")

    link_args = [
        "link",
        "-I", str(TOOLCHAIN / "android-35.jar"),
        "--manifest", str(staged_manifest),
        "--java", str(gen_java),
        "--extra-packages", extra_pkgs_arg,
        "--min-sdk-version", "26",
        "--target-sdk-version", "35",
        "--version-code", "8",
        "--version-name", "7.0.0",
        "-o", str(res_ap),
        str(res_flat),
    ]
    if assets_dir.exists():
        link_args.insert(5, "-A")
        link_args.insert(6, str(assets_dir))
    run_aapt2(link_args)
    fill_missing_r_java_stubs(by_pkg, gen_java)

    print("[PHANTOM] [2/5] Compiling R.java + Kotlin/Compose sources (K2 + Compose Plugin, JVM 17)...", flush=True)
    r_classes = build_dir / "r_classes"
    r_classes.mkdir()
    r_java_files = [str(p) for p in gen_java.rglob("*.java")]
    subprocess.run(["javac", "--release", "17", "-d", str(r_classes), *r_java_files], check=True)
    r_jar = build_dir / "r_classes.jar"
    subprocess.run(["jar", "cf", str(r_jar), "-C", str(r_classes), "."], check=True)

    app_jar = build_dir / "phantom-app.jar"
    compiler_cp = ":".join(
        str(TC_KOTLIN / j)
        for j in ("kotlin-compiler-embeddable.jar", "kotlin-stdlib.jar", "kotlin-reflect.jar", "kotlinx-coroutines-core.jar", "annotations.jar")
    )
    app_cp = ":".join([
        str(TOOLCHAIN / "android-35.jar"),
        str(r_jar),
        str(TC_KOTLIN / "kotlin-stdlib.jar"),
        str(TC_KOTLIN / "kotlinx-coroutines-core.jar"),
        str(TC_KOTLIN / "annotations.jar"),
        *[str(j) for j in deps],
    ])
    kt_files = sorted(str(p) for p in (ANDROID_ROOT / "app/src/main/kotlin").rglob("*.kt"))
    subprocess.run(
        [
            "java", "-Xmx1536m", "-cp", compiler_cp,
            "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler",
            "-no-stdlib", "-no-reflect", "-jvm-target", "17",
            f"-Xplugin={TC_KOTLIN / 'kotlin-compose-plugin.jar'}",
            "-classpath", app_cp,
            "-d", str(app_jar),
            *kt_files,
        ],
        check=True,
    )

    print("[PHANTOM] [3/5] Dexing bytecode with Google D8 (--min-api 26, cached Compose/AndroidX deps)...", flush=True)
    deps_dex_cache = PROJECT_ROOT / ".deps_dex_cache"
    dep_inputs = [
        str(TC_KOTLIN / "kotlin-stdlib.jar"),
        str(TC_KOTLIN / "kotlinx-coroutines-core.jar"),
        *[str(j) for j in deps],
    ]
    if not deps_dex_cache.exists() or not list(deps_dex_cache.glob("*.dex")):
        deps_dex_cache.mkdir(parents=True, exist_ok=True)
        print("          [Cache] Pre-dexing shared AndroidX/Compose deps once...", flush=True)
        subprocess.run(
            [
                "java", "-Xmx1536m", "-cp", str(TOOLCHAIN / "r8.jar"),
                "com.android.tools.r8.D8",
                "--release", "--intermediate", "--min-api", "26",
                "--lib", str(TOOLCHAIN / "android-35.jar"),
                "--output", str(deps_dex_cache),
                *dep_inputs,
            ],
            check=True,
        )

    app_dex_tmp = build_dir / "app_dex_tmp"
    app_dex_tmp.mkdir()
    cp_flags: list[str] = []
    for di in dep_inputs:
        cp_flags.extend(["--classpath", di])
    subprocess.run(
        [
            "java", "-Xmx1024m", "-cp", str(TOOLCHAIN / "r8.jar"),
            "com.android.tools.r8.D8",
            "--release", "--intermediate", "--min-api", "26",
            "--lib", str(TOOLCHAIN / "android-35.jar"),
            *cp_flags,
            "--output", str(app_dex_tmp),
            str(app_jar),
            str(r_jar),
        ],
        check=True,
    )

    dex_out = build_dir / "dex"
    dex_out.mkdir()
    merge_inputs = [str(p) for p in sorted(app_dex_tmp.glob("*.dex"))] + [str(p) for p in sorted(deps_dex_cache.glob("*.dex"))]
    subprocess.run(
        [
            "java", "-Xmx1536m", "-cp", str(TOOLCHAIN / "r8.jar"),
            "com.android.tools.r8.D8",
            "--release", "--min-api", "26",
            "--lib", str(TOOLCHAIN / "android-35.jar"),
            "--output", str(dex_out),
            *merge_inputs,
        ],
        check=True,
    )
    dex_files = sorted(dex_out.glob("classes*.dex"))
    assert dex_files, "D8 produced no DEX files"

    print(f"[PHANTOM] [4/5] Packaging 4-byte aligned APK ({len(dex_files)} DEX)...", flush=True)
    unsigned_apk = build_dir / f"Phantom-{variant}-unsigned.apk"
    entries: list[tuple[str, bytes, bool]] = []
    seen_names: set[str] = set()
    with zipfile.ZipFile(res_ap, "r") as zin:
        for info in zin.infolist():
            data = zin.read(info.filename)
            store = info.filename == "resources.arsc" or info.filename.endswith(".png") or info.filename.endswith(".bin")
            entries.append((info.filename, data, store))
            seen_names.add(info.filename)
    for df in dex_files:
        entries.append((df.name, df.read_bytes(), False))
        seen_names.add(df.name)
    for ej in sorted(LOCAL_DEPS.glob("*.jar")):
        with zipfile.ZipFile(ej, "r") as zj:
            for name in zj.namelist():
                if name.startswith("META-INF/services/") and not name.endswith("/") and name not in seen_names:
                    entries.append((name, zj.read(name), False))
                    seen_names.add(name)

    buf = bytearray()
    central = bytearray()
    for name, data, store in entries:
        name_b = name.encode("utf-8")
        crc = zlib.crc32(data) & 0xFFFFFFFF
        if store:
            method, comp = 0, data
            pad_len = (-(len(buf) + 30 + len(name_b))) % 4
            extra = b"\x00" * pad_len
        else:
            method = 8
            co = zlib.compressobj(9, zlib.DEFLATED, -15)
            comp = co.compress(data) + co.flush()
            extra = b""
        local_off = len(buf)
        buf += struct.pack("<IHHHHHIIIHH", 0x04034B50, 20, 0, method, 0, 0, crc, len(comp), len(data), len(name_b), len(extra))
        buf += name_b + extra + comp
        central += struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0, method, 0, 0, crc, len(comp), len(data), len(name_b), 0, 0, 0, 0, 0, local_off)
        central += name_b
    cd_off = len(buf)
    buf += central
    buf += struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, len(entries), len(entries), len(central), cd_off, 0)
    unsigned_apk.write_bytes(bytes(buf))

    print("[PHANTOM] [5/5] Signing (Scheme v1+v2+v3) & running post-build offline audit...", flush=True)
    keystore = Path(os.environ.get("PHANTOM_KEYSTORE_PATH", str(PROJECT_ROOT / ".phantom-release.keystore")))
    ks_pass = os.environ.get("PHANTOM_KEYSTORE_PASS", "local-dev-ephemeral-key")
    ks_alias = os.environ.get("PHANTOM_KEY_ALIAS", "phantom_rf")
    if not keystore.exists():
        subprocess.run(
            [
                "keytool", "-genkeypair", "-v",
                "-keystore", str(keystore),
                "-storetype", "PKCS12",
                "-alias", ks_alias,
                "-keyalg", "RSA", "-keysize", "2048", "-validity", "10000",
                "-storepass", ks_pass, "-keypass", ks_pass,
                "-dname", "CN=PHANTOM RF Vision, OU=ISAC Sensing, O=PhantomRF, L=Offline, C=US",
            ],
            check=True,
            capture_output=True,
        )

    signer_dir = build_dir / "signer"
    signer_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["javac", "-cp", str(TOOLCHAIN / "apksig.jar"), "-d", str(signer_dir), str(WORKSPACE / "tools/ApkSignAndVerify.java")],
        check=True,
    )

    out_apk = ANDROID_ROOT / f"app/build/outputs/apk/{variant}/Phantom-Visionless-Vision-v7.0.0.apk"
    out_apk.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            "java", "-cp", f"{signer_dir}:{TOOLCHAIN / 'apksig.jar'}",
            "ApkSignAndVerify",
            str(unsigned_apk), str(out_apk), str(keystore), ks_pass, ks_alias,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    print(f"          SIGN: {res.stdout.strip()}", flush=True)

    # Mandatory Zero-INTERNET & Zero-CAMERA audit on final signed binary APK
    perm_dump = run_aapt2(["dump", "permissions", str(out_apk)])
    if "android.permission.INTERNET" in perm_dump or "android.permission.CAMERA" in perm_dump:
        raise RuntimeError(f"POST-BUILD AUDIT FAILED: {out_apk} declares INTERNET or CAMERA permission!")

    dist_dir = PROJECT_ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    final_dist = dist_dir / "Phantom-Visionless-Vision-v7.0.0.apk"
    shutil.copy2(out_apk, final_dist)

    dl = Path("/sdcard/Download")
    if dl.is_dir():
        shutil.copy2(out_apk, dl / final_dist.name)
        shutil.copy2(out_apk, dl / "Phantom-Visionless-Vision-latest.apk")

    print(f"BUILD SUCCESSFUL: {final_dist} ({final_dist.stat().st_size / 1024:.1f} KB, 0 INTERNET / 0 CAMERA perms)", flush=True)
    return final_dist


def main() -> None:
    tasks = sys.argv[1:] or ["assembleRelease"]
    if "clean" in tasks:
        b = ANDROID_ROOT / "app/build"
        if b.exists():
            shutil.rmtree(b)
        print(f"Cleaned {b}")
    if any(t in tasks for t in ("test", "testDebugUnitTest", "testReleaseUnitTest", "check")):
        run_unit_tests()
    if any(t in tasks for t in ("assembleRelease", "assembleDebug", "build", "check")):
        if not any(t in tasks for t in ("test", "testDebugUnitTest", "testReleaseUnitTest")):
            run_unit_tests()
        variant = "debug" if "assembleDebug" in tasks else "release"
        assemble_apk(variant=variant)


if __name__ == "__main__":
    main()
