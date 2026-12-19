"""Lanza la app móvil, el ranking en otra ventana y Cloudflare Tunnel."""

import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL_PATTERN = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)


def extraer_url_cloudflared(linea):
    match = URL_PATTERN.search(str(linea))
    return match.group(0) if match else None


def esperar_servicio(url, process, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"El servidor terminó antes de estar disponible: {url}")
        try:
            with urlopen(url, timeout=2) as response:
                if 200 <= response.status < 500:
                    return
        except (OSError, URLError):
            time.sleep(0.5)
    raise TimeoutError(f"El servicio no respondió dentro de {timeout} segundos: {url}")


def leer_salida_tunel(stream, urls):
    for line in iter(stream.readline, ""):
        print(line.rstrip(), flush=True)
        url = extraer_url_cloudflared(line)
        if url is not None:
            urls.put(url)
    stream.close()


def detener_proceso(process, name):
    if process is None or process.poll() is not None:
        return
    print(f"Deteniendo {name}...")
    try:
        process.send_signal(signal.SIGTERM)
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def _print_missing_cloudflared():
    print("No se encontró cloudflared en PATH. No se instaló automáticamente.")
    print("Instálalo manualmente en Windows con:")
    print("  winget install Cloudflare.cloudflared")
    print("Alternativa: instala ngrok y crea un túnel HTTPS con:")
    print("  ngrok http 8501")
    print("Luego genera su QR con:")
    print("  python qr_generar.py https://TU-DOMINIO-NGROK")


def main():
    cloudflared = shutil.which("cloudflared")
    if cloudflared is None:
        _print_missing_cloudflared()
        return 1

    processes = []
    try:
        mobile = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run",
                str(ROOT / "app_movil.py"),
                "--server.port=8501",
                "--server.address=127.0.0.1",
                "--browser.gatherUsageStats=false",
            ],
            cwd=str(ROOT),
        )
        processes.append(("aplicación móvil", mobile))
        board = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run",
                str(ROOT / "ranking.py"),
                "--server.port=8502",
                "--server.address=127.0.0.1",
                "--browser.gatherUsageStats=false",
            ],
            cwd=str(ROOT),
        )
        processes.append(("pantalla de ranking", board))

        print("Iniciando las dos páginas locales...")
        esperar_servicio("http://127.0.0.1:8501/_stcore/health", mobile)
        esperar_servicio("http://127.0.0.1:8502/_stcore/health", board)

        tunnel = subprocess.Popen(
            [
                cloudflared,
                "tunnel",
                "--url",
                "http://127.0.0.1:8501",
                "--no-autoupdate",
            ],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        processes.append(("túnel HTTPS", tunnel))
        urls = queue.Queue()
        reader = threading.Thread(
            target=leer_salida_tunel,
            args=(tunnel.stdout, urls),
            daemon=True,
        )
        reader.start()
        try:
            public_url = urls.get(timeout=90)
        except queue.Empty as exc:
            raise RuntimeError(
                "Cloudflare Tunnel no entregó una URL trycloudflare.com en 90 segundos."
            ) from exc

        print("\n" + "=" * 76)
        print("ENLACE HTTPS PARA EL QR")
        print(public_url)
        print("=" * 76)
        print("El QR se actualizará en la pantalla de ranking.")
        print("Pantalla de ranking local: http://localhost:8502")
        print("La dirección del túnel cambia cada vez que se reinicia.")
        print(
            "Mantén el portátil encendido, conectado a internet y al cargador; "
            "desactiva la suspensión durante el evento."
        )

        subprocess.run(
            [
                sys.executable,
                str(ROOT / "qr_generar.py"),
                public_url,
                "--output",
                str(ROOT / "qr_feria.png"),
            ],
            cwd=str(ROOT),
            check=True,
        )
        webbrowser.open("http://127.0.0.1:8502", new=2)
        print("\nPulsa Ctrl+C para cerrar ordenadamente las aplicaciones y el túnel.")
        while True:
            for name, process in processes:
                exit_code = process.poll()
                if exit_code is not None:
                    raise RuntimeError(
                        f"{name} terminó inesperadamente (código {exit_code})."
                    )
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nCierre solicitado.")
        return 0
    except (OSError, RuntimeError, subprocess.SubprocessError, TimeoutError) as exc:
        print(f"ERROR al iniciar EcoSort Feria: {exc}")
        return 1
    finally:
        for name, process in reversed(processes):
            detener_proceso(process, name)


if __name__ == "__main__":
    raise SystemExit(main())
