"""Build a single-file PaperLens executable with PyInstaller.

    pip install -e . pyinstaller
    python build_tools/build_app.py          -> dist/PaperLens(.exe)

Run on the OS you want a binary for; PyInstaller does not cross-compile.
The GitHub Actions workflow in .github/workflows/build.yml does this on
Windows, macOS and Linux runners and attaches the results to a release.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import PyInstaller.__main__

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sep = ";" if os.name == "nt" else ":"

args = [
    "launcher.py",
    "--name=PaperLens",
    "--onefile",
    "--clean",
    "--noconfirm",
    f"--add-data=app.py{sep}.",
    f"--add-data=paperlens{sep}paperlens",
    f"--add-data=.streamlit{sep}.streamlit",
    # streamlit ships static assets + needs its package metadata at runtime
    "--collect-all=streamlit",
    "--collect-data=altair",
    "--collect-data=pydeck",
    "--collect-all=pymupdf",
    "--hidden-import=paperlens",
    "--hidden-import=paperlens.analyze",
    "--hidden-import=paperlens.engine",
    "--hidden-import=yaml",
    "--hidden-import=requests",
    # not used by the app; keeps the binary smaller
    "--exclude-module=matplotlib",
    "--exclude-module=scipy",
    "--exclude-module=IPython",
    "--exclude-module=notebook",
    "--exclude-module=sentence_transformers",
    "--exclude-module=torch",
    "--exclude-module=tkinter",
    "--exclude-module=pytest",
    "--exclude-module=_pytest",
    "--exclude-module=cv2",
    "--exclude-module=onnxruntime",
    "--exclude-module=playwright",
]
if os.name == "nt":
    args.append("--icon=build_tools/icon.ico")
    args.append("--version-file=build_tools/version_info.txt")

print("pyinstaller", " ".join(args))
PyInstaller.__main__.run(args)
out = ROOT / "dist" / ("PaperLens.exe" if os.name == "nt" else "PaperLens")
print(f"\nbuilt {out}  ({out.stat().st_size / 1e6:.0f} MB)" if out.exists() else "\nbuild failed", file=sys.stderr)
