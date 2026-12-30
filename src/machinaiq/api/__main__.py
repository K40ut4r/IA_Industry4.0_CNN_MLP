"""Serve the API: ``python -m machinaiq.api [--host 127.0.0.1] [--port 8000]``.

Always one worker: replay state lives in the process and the evidence store is locked to it
(see ``machinaiq.api.app.StoreLock``).
"""

from __future__ import annotations

import argparse

import uvicorn


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    uvicorn.run("machinaiq.api.app:app", host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
