"""uvicorn entrypoint for the standalone nsfw engine (port 8093, GPU).

    python -m nsfw.__main__

Runs the shared server.app with DAMAI_ENGINE=nsfw, which is what mounts
/v1/nsfw and the nsfw-vit model card.
"""

from __future__ import annotations

import os

import uvicorn

from server.app import app

if __name__ == "__main__":
    uvicorn.run(
        app,
        host=os.environ.get("DAMAI_HOST", "0.0.0.0"),
        port=int(os.environ.get("DAMAI_NSFW_PORT", "8093")),
        log_level=os.environ.get("DAMAI_LOG_LEVEL", "info"),
        access_log=False,
    )
