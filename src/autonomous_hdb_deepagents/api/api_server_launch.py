"""
api_server_launch.py
---------------------
Dev-only launcher: runs the FastAPI app with auto-reload on source changes.

For production/Docker, start.sh runs uvicorn directly without reload --
reload=True spawns a StatReload subprocess that restarts the whole app on
every source edit, which is convenient for local development but not what
you want in a container.

Windows note: uvicorn's StatReload sends the running server a shutdown signal
across processes to restart it. Starlette's lifespan handler logs that as an
ERROR-level CancelledError/KeyboardInterrupt traceback even on a successful
reload -- you'll see "Application startup complete." print a second time
right after it, which is the real signal the reload actually worked. This is
uvicorn's own reload cycle, not a crash in this app; see
https://github.com/encode/uvicorn/issues/1579.
"""

import os

import uvicorn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))            # .../api
REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", "..", ".."))
SRC = os.path.join(REPO_ROOT, "src")

if __name__ == "__main__":
    uvicorn.run(
        "autonomous_hdb_deepagents.api.api_server:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        # Only the package source, not the whole repo -- the seed CSVs in
        # db/init/data alone are ~90 MB and would make every save on a
        # dependency get StatReload scanning them too.
        reload_dirs=[SRC],
    )
