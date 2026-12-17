"""Start the built binary against a fake Ollama and check the UI answers on its port.
Used by CI on every OS; also handy locally:  python build_tools/smoke_test.py linux
"""
import os, subprocess, sys, time, threading
from pathlib import Path
import requests

root = Path(__file__).resolve().parent.parent
tag = sys.argv[1] if len(sys.argv) > 1 else "linux"
exe = root / "dist" / ("PaperLens.exe" if tag.startswith("windows") else "PaperLens")
assert exe.exists(), exe

fake = subprocess.Popen([sys.executable, str(root / "tests" / "fake_ollama.py"), "11435"])
time.sleep(1.5)
env = dict(os.environ, PAPERLENS_LLM__HOST="http://127.0.0.1:11435", PAPERLENS_EMBED__HOST="http://127.0.0.1:11435",
           PAPERLENS_DATA_DIR=str(root / "dist" / "smoke_data"), PAPERLENS_PORT="8765")
app = subprocess.Popen([str(exe)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
log = []
threading.Thread(target=lambda: [log.append(l) for l in app.stdout], daemon=True).start()
ok = False
try:
    for _ in range(180):
        if app.poll() is not None:
            break
        try:
            if requests.get("http://127.0.0.1:8765/_stcore/health", timeout=1).ok:
                html = requests.get("http://127.0.0.1:8765/", timeout=5).text
                ok = "<title>" in html.lower()
                break
        except Exception:
            pass
        time.sleep(1)
finally:
    for p in (app, fake):
        p.kill()
print("".join(log)[-3000:])
print("SMOKE TEST", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
