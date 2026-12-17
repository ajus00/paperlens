"""Zip the built binary with a short README for the release page.
    python build_tools/package.py windows|macos-arm64|linux
"""
import sys, zipfile, os
from pathlib import Path
tag = sys.argv[1]
root = Path(__file__).resolve().parent.parent
exe = root / "dist" / ("PaperLens.exe" if tag.startswith("windows") else "PaperLens")
assert exe.exists(), exe
out = root / "dist" / f"PaperLens-{tag}.zip"
note = """PaperLens  -  offline research paper analysis
https://github.com/ajus00/paperlens

1. Install Ollama from https://ollama.com/download (the local model runtime).
2. Double-click PaperLens. First run downloads two models (~5 GB) and shows progress.
3. Your browser opens on the app. Keep the console window open while you use it.

Windows SmartScreen / macOS Gatekeeper will warn because the binary is not code-signed:
Windows: More info -> Run anyway.   macOS: right-click -> Open, or `xattr -d com.apple.quarantine PaperLens`.
Linux: chmod +x PaperLens.

Data and config live in ~/.paperlens  (config.yaml selects models and backends).
"""
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(exe, exe.name)
    z.writestr("README.txt", note)
    z.write(root / "LICENSE", "LICENSE")
print(out, f"{out.stat().st_size/1e6:.0f} MB")
