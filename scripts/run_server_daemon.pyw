"""Detached background launcher for Quant Alpha Engine (FastAPI/Uvicorn).

Designed to be run via pythonw.exe (e.g., Windows Task Scheduler) so the server
keeps running independently of any terminal or AI session without opening a console window.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
LOGS_DIR = ROOT_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOGS_DIR / "server_daemon.log"

# pythonw.exe has no console; redirect stdout/stderr before uvicorn initializes logging.
_log_handle = open(LOG_FILE, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
sys.stdout = _log_handle
sys.stderr = _log_handle

os.chdir(ROOT_DIR)
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def main() -> None:
    import uvicorn

    host = os.getenv("QUANT_ALPHA_HOST", "127.0.0.1")
    port = int(os.getenv("QUANT_ALPHA_PORT", "8001"))

    uvicorn.run(
        "quant_alpha.api.app:app",
        host=host,
        port=port,
        log_level="info",
        access_log=True,
        use_colors=False,
    )


if __name__ == "__main__":
    main()
