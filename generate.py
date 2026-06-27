#!/usr/bin/env python3
"""
Usage:
  python generate.py "a tiny astronaut on the moon"
  python generate.py "portrait of a cat" --size 512x512 --steps 4 --seed 42
"""
import argparse
import base64
import sys
from datetime import datetime
from pathlib import Path

import requests

DEFAULT_URL = "http://localhost:8118/v1/images/generations"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", help="Image generation prompt")
    parser.add_argument("--host", default=None, help="API hostname (e.g. example.com:8118)")
    parser.add_argument("--size", default="1024x1024", help="WxH (default: 1024x1024)")
    parser.add_argument("--steps", type=int, default=2, help="Inference steps (default: 2)")
    parser.add_argument("--guidance", type=float, default=4.5, help="CFG guidance scale (default: 4.5)")
    parser.add_argument("--seed", type=int, default=None, help="Fixed seed for reproducibility")
    parser.add_argument("--out", default=".", help="Output directory (default: current dir)")
    args = parser.parse_args()

    api_url = f"http://{args.host}/v1/images/generations" if args.host else DEFAULT_URL

    payload = {
        "prompt": args.prompt,
        "size": args.size,
        "n": 1,
        "response_format": "b64_json",
        "num_inference_steps": args.steps,
        "guidance_scale": args.guidance,
    }
    if args.seed is not None:
        payload["seed"] = args.seed

    print(f"Generating: {args.prompt!r}")
    try:
        resp = requests.post(api_url, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        print(f"ERROR: Cannot connect to {api_url}. Is the server running?", file=sys.stderr)
        sys.exit(1)
    except requests.exceptions.HTTPError as e:
        print(f"ERROR: {e}\n{resp.text}", file=sys.stderr)
        sys.exit(1)

    b64 = resp.json()["data"][0]["b64_json"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) / f"sana_{timestamp}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(base64.b64decode(b64))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
