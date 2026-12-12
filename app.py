"""Entrypoint lokal untuk menjalankan aplikasi Kurasi Foto (FastAPI + Darkroom UI)."""

from __future__ import annotations

import threading
import time
import webbrowser

import uvicorn


def _open_browser_later(url: str, delay: float = 1.2) -> None:
    time.sleep(delay)
    webbrowser.open(url)


def main() -> None:
    host = "127.0.0.1"
    port = 8000
    url = f"http://{host}:{port}"
    print(f"Kurasi Foto berjalan di {url} (tekan Ctrl+C untuk berhenti)")
    threading.Thread(target=_open_browser_later, args=(url,), daemon=True).start()
    uvicorn.run("web.server:app", host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
