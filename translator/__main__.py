"""uvicorn entrypoint for the standalone translator engine (port 8094, CPU).

    python -m translator.__main__

Runs the shared server.app with DAMAI_ENGINE=translator, which is what mounts
/v1/translate and the two opus-mt model cards.
"""

from __future__ import annotations

import os

import uvicorn

from server.app import app

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.environ.get("DAMAI_HOST", "0.0.0.0"),
        port=int(os.environ.get("DAMAI_TRANSLATE_PORT", "8094")),
        log_level=os.environ.get("DAMAI_LOG_LEVEL", "info"),
        access_log=False,
    )
