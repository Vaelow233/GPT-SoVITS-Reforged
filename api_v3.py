import argparse
import asyncio
import sys
from pathlib import Path

import uvicorn

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "GPT_SoVITS"))

from tools.api_v3.persistence import migrate
from tools.api_v3.server import app

parser = argparse.ArgumentParser(description="GPT-SoVITS-Reforged API v3")
parser.add_argument("-H", "--host", required=True)
parser.add_argument("-p", "--port", type=int, required=True)
parser.add_argument("-d", "--device", required=True, choices=("cu128", "cu126", "cpu"))
parser.add_argument("-t", "--token", required=True)
parser.add_argument("--use-half-precision", choices=("true", "false"), default="false")
args = parser.parse_args()

if not 1 <= args.port <= 65535:
    parser.error("--port must be between 1 and 65535")
if not args.token.strip():
    parser.error("--token must not be empty")
if not args.host.strip():
    parser.error("--host must not be empty")

host = args.host
port = args.port
token = args.token
device = "cpu" if args.device == "cpu" else "cuda:0"
use_half_precision = (device != "cpu" and args.use_half_precision == "true")

async def main():
    try:
        app.state.device = device
        app.state.token = token
        app.state.use_half_precision = use_half_precision
        await migrate()
        await uvicorn.Server(uvicorn.Config(app, host=host, port=port, workers=1)).serve()
    except Exception as e:
        print("Failed to run the server", e)
        raise e

if __name__ == "__main__":
    asyncio.run(main())
