"""python -m parallax.api  [--host 127.0.0.1] [--port 8000]"""

import argparse

import uvicorn

from parallax.api.app import create_app

parser = argparse.ArgumentParser(prog="python -m parallax.api")
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=8000)
args = parser.parse_args()
uvicorn.run(create_app(), host=args.host, port=args.port)
