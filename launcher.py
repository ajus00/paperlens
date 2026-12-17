"""Desktop launcher — what the packaged PaperLens.exe / PaperLens binary runs.

    1. finds Ollama (or opens its download page and waits)
    2. pulls the two default models on first run, with progress
    3. starts the Streamlit UI and opens the browser

Also runnable from source:  python launcher.py
Data stays in ~/.paperlens like the CLI; config in ~/.paperlens/config.yaml.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import requests

APP_NAME = "PaperLens"
PORT = int(os.environ.get("PAPERLENS_PORT", "8501"))


def app_dir() -> Path:
    # PyInstaller puts bundled data under sys._MEIPASS; from source it's this file's folder
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))


def say(msg: str) -> None:
    print(msg, flush=True)


def ollama_up(host: str) -> bool:
    try:
        return requests.get(f"{host}/api/tags", timeout=2).ok
    except Exception:  # noqa: BLE001
        return False


def start_ollama(host: str) -> bool:
    """If the Ollama server isn't running but the CLI exists, start it."""
    exe = shutil.which("ollama")
    if not exe:
        # Windows installs it per-user without always touching PATH
        cand = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if cand.exists():
            exe = str(cand)
    if not exe:
        return False
    say("starting Ollama server ...")
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}  # type: ignore[attr-defined]
    subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **flags)
    for _ in range(30):
        time.sleep(1)
        if ollama_up(host):
            return True
    return False


def ensure_ollama(host: str) -> None:
    if ollama_up(host) or start_ollama(host):
        return
    say("\nOllama is not installed (or not running). PaperLens needs it to run the local model.")
    say("Opening https://ollama.com/download — install it, then come back here.\n")
    webbrowser.open("https://ollama.com/download")
    while not (ollama_up(host) or start_ollama(host)):
        say("  waiting for Ollama ... (Ctrl-C to quit)")
        time.sleep(5)
    say("Ollama is running.")


def installed_models(host: str) -> set[str]:
    try:
        names = {m["name"] for m in requests.get(f"{host}/api/tags", timeout=5).json().get("models", [])}
    except Exception:  # noqa: BLE001
        return set()
    return names | {n.split(":")[0] for n in names}


def pull_model(host: str, name: str) -> None:
    say(f"\ndownloading model {name} (one-time; this is the big download) ...")
    with requests.post(f"{host}/api/pull", json={"name": name, "stream": True}, stream=True, timeout=None) as r:
        r.raise_for_status()
        last = ""
        for line in r.iter_lines():
            if not line:
                continue
            ev = json.loads(line)
            if "error" in ev:
                raise RuntimeError(ev["error"])
            status = ev.get("status", "")
            total, done = ev.get("total"), ev.get("completed")
            if total and done is not None:
                pct = 100.0 * done / max(total, 1)
                bar = "#" * int(pct / 4) + "-" * (25 - int(pct / 4))
                msg = f"  [{bar}] {pct:5.1f}%  {done / 1e9:.2f}/{total / 1e9:.2f} GB  {status}"
            else:
                msg = f"  {status}"
            if msg != last:
                print("\r" + msg[:110].ljust(110), end="", flush=True)
                last = msg
    print()
    say(f"  {name} ready")


def ensure_models(host: str, models: list[str]) -> None:
    have = installed_models(host)
    for m in models:
        if m in have or m.split(":")[0] in have:
            say(f"model present: {m}")
        else:
            pull_model(host, m)


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def open_when_ready(url: str) -> None:
    for _ in range(120):
        try:
            if requests.get(url + "/_stcore/health", timeout=1).ok:
                webbrowser.open(url)
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)


def main() -> int:
    base = app_dir()
    sys.path.insert(0, str(base))
    os.chdir(base)
    from paperlens.config import Settings  # noqa: E402  (after sys.path tweak for the frozen app)

    settings = Settings.load()
    say(f"{APP_NAME}  —  data in {settings.data_dir}")
    say(f"config: {Path('~/.paperlens/config.yaml').expanduser()}  (edit to change models or backends)\n")

    llm_backend = str(settings.get("llm.backend", "ollama"))
    emb_backend = str(settings.get("embed.backend", "ollama"))
    host = str(settings.get("llm.host", "http://localhost:11434"))
    if "ollama" in (llm_backend, emb_backend):
        ensure_ollama(host)
        want = []
        if llm_backend == "ollama":
            want.append(str(settings.get("llm.model")))
        if emb_backend == "ollama":
            want.append(str(settings.get("embed.model")))
        ensure_models(host, want)

    port = PORT
    while not port_free(port):
        port += 1
    url = f"http://localhost:{port}"
    say(f"\nstarting the app at {url}  (close this window to stop)\n")
    threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()

    import streamlit.web.cli as stcli  # noqa: E402

    sys.argv = [
        "streamlit", "run", str(base / "app.py"),
        "--global.developmentMode=false",
        "--server.headless=true",
        f"--server.port={port}",
        "--browser.gatherUsageStats=false",
        "--theme.primaryColor=#0a5bd3",
    ]
    return int(stcli.main() or 0)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
