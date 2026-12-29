"""Crear un entorno local con Python 3.11. Uso: python scripts/setup.py [--cuda]."""
import argparse
import os
import platform
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true", help="Instalar PyTorch CUDA 12.4 para NVIDIA compatible")
    args = parser.parse_args()
    if args.cuda and platform.system() == "Darwin":
        raise SystemExit("CUDA no está disponible en macOS. Usa la instalación CPU.")
    if sys.version_info[:2] != (3, 11):
        raise SystemExit("Se requiere Python 3.11 para esta instalación.")
    env = ROOT / ".venv"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(env)
    def run(*args):
        subprocess.run([str(python), "-m", "pip", *args], cwd=ROOT, check=True)
    run("install", "--upgrade", "pip")
    if platform.system() == "Darwin":
        run("install", "torch==2.6.0", "torchvision==0.21.0")
    else:
        index = "https://download.pytorch.org/whl/cu124" if args.cuda else "https://download.pytorch.org/whl/cpu"
        run("install", "torch==2.6.0", "torchvision==0.21.0", "--index-url", index)
    run("install", "-r", "backend/requirements.txt")
    subprocess.run([str(python), "-m", "unittest", "discover", "-s", "tests"], cwd=ROOT, check=True)
    print("Instalación completada. Inicia el servidor con scripts/run.py.")

if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Falló la instalación o una prueba (código {exc.returncode}).") from exc
