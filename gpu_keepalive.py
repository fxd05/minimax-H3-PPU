#!/usr/bin/env python3
"""Keep one visible GPU lightly compute-active with a small persistent workload."""
from __future__ import annotations

import argparse
import signal
import time

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="Visible CUDA device to use.")
    parser.add_argument(
        "--matrix-size",
        type=int,
        default=1024,
        help="Square BF16 matrix dimension; three matrices use about 6 MiB at the default.",
    )
    parser.add_argument(
        "--sleep-ms",
        type=float,
        default=5.0,
        help="Sleep between matmuls to reduce contention; use 0 for maximum compute occupancy.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.matrix_size < 64:
        raise ValueError("--matrix-size must be at least 64")
    if args.sleep_ms < 0:
        raise ValueError("--sleep-ms must be non-negative")
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device is available for GPU keepalive")

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must select a CUDA device")
    torch.cuda.set_device(device)
    left = torch.randn((args.matrix_size, args.matrix_size), device=device, dtype=torch.bfloat16)
    right = torch.randn_like(left)
    output = torch.empty_like(left)
    running = True

    def stop(_signum: int, _frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    print(
        f"GPU keepalive active on {device}: {args.matrix_size}x{args.matrix_size} BF16 matmul, "
        f"sleep={args.sleep_ms:g} ms",
        flush=True,
    )
    with torch.no_grad():
        while running:
            torch.matmul(left, right, out=output)
            if args.sleep_ms:
                time.sleep(args.sleep_ms / 1000.0)
    torch.cuda.synchronize(device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
