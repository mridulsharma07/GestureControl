# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 6.x specification for Gesture Control (Linux ONEDIR build)."""

from pathlib import Path

import PySide6
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

# Portable project root derived from the spec file location (no hardcoded paths)
PROJECT_ROOT = Path(SPECPATH).resolve()

# ----------------------------------------------------------------------
# Data Files & Submodules
# ----------------------------------------------------------------------

datas = []
binaries = []
hiddenimports = []

# MediaPipe model files (.tflite, .binarypb, .txt) and native bindings
datas += collect_data_files(
    "mediapipe",
    excludes=["**/*.py", "**/__pycache__/**", "**/*.so", "**/*.so.*"],
)
binaries += collect_dynamic_libs("mediapipe")
hiddenimports += collect_submodules(
    "mediapipe",
    filter=lambda name: not name.startswith(
        ("mediapipe.tasks.python.genai", "mediapipe.tasks.python.test")
    ),
)

# OpenCV & NumPy native extensions and OpenCV loader config files
datas += collect_data_files(
    "cv2",
    excludes=["**/__pycache__/**"],
)
binaries += collect_dynamic_libs("cv2")
binaries += collect_dynamic_libs("numpy")

# Explicit PySide6 Qt plugins (platforms, imageformats, multimedia + FFmpeg)
qt_plugins_dir = Path(PySide6.__file__).resolve().parent / "Qt" / "plugins"
qt_plugin_groups = (
    "platforms",
    "imageformats",
    "multimedia",
    "iconengines",
    "xcbglintegrations",
    "platformthemes",
    "wayland-graphics-integration-client",
    "wayland-shell-integration",
)

for group in qt_plugin_groups:
    group_dir = qt_plugins_dir / group
    if not group_dir.is_dir():
        continue
    target_rel = f"PySide6/Qt/plugins/{group}"
    for so_file in sorted(group_dir.glob("*.so*")):
        # Skip the QtPdf image format plugin so QtPdf binaries are not pulled in
        if group == "imageformats" and so_file.name == "libqpdf.so":
            continue
        binaries.append((str(so_file), target_rel))

# Ensure QtMultimedia is explicitly analyzed for QMediaDevices / QAudioSink
hiddenimports += [
    "PySide6.QtMultimedia",
]

# ----------------------------------------------------------------------
# Exclusions
# ----------------------------------------------------------------------

excludes = [
    # Unused PySide6 WebEngine & PDF modules
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    # Unused heavy packages not required by MediaPipe Hands or the GUI
    "jax",
    "jaxlib",
    "scipy",
    "tkinter",
    # Windows-only optional dependencies in system_controls.py
    "pycaw",
    "comtypes",
    "pyautogui",
]

# ----------------------------------------------------------------------
# Analysis & Bundle Assembly (ONEDIR)
# ----------------------------------------------------------------------

a = Analysis(
    [str(PROJECT_ROOT / "ui_window.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="GestureControl",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="GestureControl",
)
