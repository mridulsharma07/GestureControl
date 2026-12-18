# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 6.x specification for Gesture Control (Windows x64 ONEDIR GUI build)."""

from pathlib import Path

import PySide6
from PySide6.QtCore import QLibraryInfo
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

# Portable project root derived from the spec file location (safe for GitHub Actions)
PROJECT_ROOT = Path(SPECPATH).resolve()

# ----------------------------------------------------------------------
# Data Files, Native Binaries & Submodules
# ----------------------------------------------------------------------

datas = []
binaries = []
hiddenimports = []

# MediaPipe model assets (.tflite, .binarypb, .txt) without duplicating .pyd/.dll binaries
datas += collect_data_files(
    "mediapipe",
    excludes=["**/*.py", "**/__pycache__/**", "**/*.pyd", "**/*.dll"],
)
binaries += collect_dynamic_libs("mediapipe")
hiddenimports += collect_submodules(
    "mediapipe",
    filter=lambda name: not name.startswith(
        ("mediapipe.tasks.python.genai", "mediapipe.tasks.python.test")
    ),
)

# OpenCV & NumPy binaries and OpenCV loader config files (no duplicate .pyd/.dll in datas)
datas += collect_data_files(
    "cv2",
    excludes=["**/__pycache__/**", "**/*.pyd", "**/*.dll"],
)
binaries += collect_dynamic_libs("cv2")
binaries += collect_dynamic_libs("numpy")

# Windows-only dependencies lazily imported in system_controls.py
hiddenimports += collect_submodules("pycaw")
hiddenimports += collect_submodules("comtypes")
hiddenimports += collect_submodules("pyautogui")

# QtMultimedia hidden import for QMediaDevices / QAudioSink
hiddenimports += [
    "PySide6.QtMultimedia",
]

# PySide6 Windows Qt plugins (.dll) preserving the package's plugin layout
pyside_root = Path(PySide6.__file__).resolve().parent
qt_plugins_dir = Path(QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)).resolve()
if not qt_plugins_dir.is_dir():
    qt_plugins_dir = pyside_root / "plugins"

try:
    rel_plugins_prefix = qt_plugins_dir.relative_to(pyside_root).as_posix()
except ValueError:
    rel_plugins_prefix = "plugins"

qt_plugin_groups = (
    "platforms",
    "imageformats",
    "iconengines",
    "multimedia",
    "styles",
)

for group in qt_plugin_groups:
    group_dir = qt_plugins_dir / group
    if not group_dir.is_dir():
        continue
    target_rel = f"PySide6/{rel_plugins_prefix}/{group}"
    for dll_file in sorted(group_dir.glob("*.dll")):
        # Skip QtPdf image format plugin so excluded QtPdf DLLs are not pulled in
        if group == "imageformats" and dll_file.name.lower() == "qpdf.dll":
            continue
        binaries.append((str(dll_file), target_rel))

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
]

# ----------------------------------------------------------------------
# Analysis & Bundle Assembly (Windows ONEDIR GUI)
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
    console=False,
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
