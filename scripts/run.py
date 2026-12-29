"""Iniciar el servidor local con el entorno del proyecto."""
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]

def open_browser():
    for _ in range(90):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2):
                webbrowser.open("http://127.0.0.1:8000/")
                return
        except OSError:
            time.sleep(1)

if __name__ == "__main__":
    env = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not env.exists():
        raise SystemExit("Ejecuta primero python scripts/setup.py.")
    threading.Thread(target=open_browser, daemon=True).start()
    try:
        raise SystemExit(subprocess.call(
            [str(env), "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "8000"],
            cwd=ROOT))
    except KeyboardInterrupt:
        sys.exit(0)
