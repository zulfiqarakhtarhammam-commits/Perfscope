"""Start the PerfScope dashboard and open it in the browser.

    python -m perfscope.app            (start_dashboard.bat / ./start_dashboard.sh do this)
    python -m perfscope.app 8600       (another port)
Stop it with Ctrl+C or by closing the window."""
from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def free_port(start: int) -> int:
    for port in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("no free port found between %d and %d" % (start, start + 49))


def main(argv: list[str]) -> int:
    nums = [a for a in argv[1:] if a.isdigit()]
    port = free_port(int(nums[0]) if nums else 8501)
    url = f"http://localhost:{port}"
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard" / "app.py"),
           "--server.port", str(port), "--server.headless", "true", "--browser.gatherUsageStats", "false"]
    print(f"Starting the PerfScope dashboard at {url} ...", flush=True)
    proc = subprocess.Popen(cmd, cwd=ROOT)
    try:
        t0 = time.time()
        while time.time() - t0 < 120:
            if proc.poll() is not None:
                print("The dashboard stopped while starting; see the messages above.")
                return proc.returncode or 1
            try:
                urllib.request.urlopen(url + "/_stcore/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        print(f"Dashboard ready: {url}  (keep this window open; Ctrl+C to stop)", flush=True)
        if "--no-browser" not in argv:
            webbrowser.open(url)
        return proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        return 0


if __name__ == "__main__":
    sys.exit(main([a for a in sys.argv]))
