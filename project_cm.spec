# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

block_cipher = None
BASE_DIR = Path(SPECPATH).resolve()

datas = [
    (str(BASE_DIR / "best.pt"), "."),
    (str(BASE_DIR / "training_artifacts"), "training_artifacts"),
    (str(BASE_DIR / "samples"), "samples"),
]

hiddenimports = [
    "ultralytics",
    "cv2",
    "numpy",
    "PIL",
    "arabic_reshaper",
    "bidi",
]

a = Analysis(
    ["main.py"],
    pathex=[str(BASE_DIR)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ProjectCM_Measure",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="ProjectCM_Measure",
)
