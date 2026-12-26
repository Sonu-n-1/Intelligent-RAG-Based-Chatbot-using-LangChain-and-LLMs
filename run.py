#!/usr/bin/env python
"""One-command launcher: builds the index if needed, starts the app and opens your browser.

    python run.py                # http://localhost:8501
    python run.py --port 8600
"""
import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def free_port(start: int) -> int:
    """First port from `start` that nothing is listening on."""
    for port in range(start, start + 20):
        with socket.socket() as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


def wait_until_up(port: int, proc: subprocess.Popen, timeout: int = 180) -> bool:
    # No proxy: a system or college proxy must not intercept a request to this computer.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    end = time.time() + timeout
    while time.time() < end and proc.poll() is None:
        try:
            with opener.open(f"http://127.0.0.1:{port}/_stcore/health", timeout=2):
                return True
        except Exception:
            time.sleep(1)
    return False


def open_browser(url: str) -> bool:
    if sys.platform.startswith("win"):
        try:
            os.startfile(url)  # asks Windows to use the default browser
            return True
        except OSError:
            pass
    try:
        return webbrowser.open(url)
    except webbrowser.Error:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8501)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    from rag_chatbot.config import Settings
    from rag_chatbot.utils import skip_streamlit_email_prompt
    from rag_chatbot.vectorstore import index_exists

    if not index_exists(Settings.from_env()):
        print("No index found - building it now (first run downloads the embedding model)...")
        if subprocess.call([sys.executable, str(ROOT / "ingest.py")], cwd=ROOT) != 0:
            print("Index build failed. Run `python doctor.py` to diagnose.")
            return 1

    skip_streamlit_email_prompt()
    port = free_port(args.port)
    if port != args.port:
        print(f"Port {args.port} is busy (an older copy may still be running); using {port}.")
    url = f"http://localhost:{port}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port),
         "--server.headless", "true"],
        cwd=ROOT,
    )
    try:
        if wait_until_up(port, proc):
            print(f"\nApp is running at {url}  (press Ctrl+C here to stop)\n", flush=True)
            if not open_browser(url):
                print(f"Could not open a browser. Copy this into your browser: {url}")
        else:
            print("The app did not start; see the messages above.")
        return proc.wait()
    except KeyboardInterrupt:
        print("\nStopping...")
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        return 0


if __name__ == "__main__":
    sys.exit(main())
