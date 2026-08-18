#!/usr/bin/env python3
"""Create WorldArena RobotWin training JSONL records from cleaned episodes."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterator

DEFAULT_ROOTS = (
    #Path("/lpai/dataset/worldarena-robotwin-cleaned"),
    Path("/lpai/volumes/base-eb-ali-wl/dulingyi/fang/white"),
)
REQUIRED_FILES = {
    "first_frame": "first_frame.png",
    "reference_video": "white_robot.mp4",
    "target_video": "head_color.mp4",
    "instruction": "instruction.txt",
}


def resolve_dataset_root(path: str | None) -> Path:
    if path is not None:
        root = Path(path)
        if not root.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {root}")
        return root

    for root in DEFAULT_ROOTS:
        if root.is_dir():
            return root

    expected = " or ".join(str(root) for root in DEFAULT_ROOTS)
    raise FileNotFoundError(f"Dataset directory does not exist: {expected}")


def iter_episode_dirs(root: Path) -> Iterator[Path]:
    for instruction_path in sorted(root.rglob(REQUIRED_FILES["instruction"])):
        yield instruction_path.parent


def build_record(episode_dir: Path, record_id: str) -> dict[str, str]:
    paths = {key: episode_dir / filename for key, filename in REQUIRED_FILES.items()}
    missing = [str(path) for key, path in paths.items() if key != "instruction" and not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required files: " + ", ".join(missing))

    instruction = paths["instruction"].read_text(encoding="utf-8").strip()
    if not instruction:
        raise ValueError(f"Instruction is empty: {paths['instruction']}")

    return {
        "id": record_id,
        "first_frame": os.path.abspath(paths["first_frame"]),
        "reference_video": os.path.abspath(paths["reference_video"]),
        "instruction": instruction,
        "target_video": os.path.abspath(paths["target_video"]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert cleaned WorldArena RobotWin episodes to training JSONL."
    )
    parser.add_argument(
        "--root",
        help="Dataset root. Defaults to the valid WorldArena RobotWin mount.",
    )
    parser.add_argument(
        "--output",
        default=str(Path.home() / "worldarena_robotwin_train.jsonl"),
        help="Output JSONL path (default: ~/worldarena_robotwin_train.jsonl).",
    )
    parser.add_argument(
        "--id-prefix",
        default="rollout",
        help="Prefix for sequential record IDs (default: rollout).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate episodes and print the record count without writing output.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        root = resolve_dataset_root(args.root)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2

    output = Path(args.output).expanduser()
    if output.exists() and not args.overwrite and not args.dry_run:
        print(
            f"Output already exists: {output}. Re-run with --overwrite to replace it.",
            file=sys.stderr,
        )
        return 2

    episodes = list(iter_episode_dirs(root))
    if not episodes:
        print(f"No {REQUIRED_FILES['instruction']} files found under {root}", file=sys.stderr)
        return 2

    skipped = 0
    written = 0
    temporary_output = output.with_name(f".{output.name}.tmp")

    if not args.dry_run:
        output.parent.mkdir(parents=True, exist_ok=True)
        if temporary_output.exists():
            temporary_output.unlink()
        destination = temporary_output.open("w", encoding="utf-8")
    else:
        destination = None

    try:
        for index, episode_dir in enumerate(episodes, start=1):
            record_id = f"{args.id_prefix}-{index:04d}"
            try:
                record = build_record(episode_dir, record_id)
            except (FileNotFoundError, ValueError, UnicodeDecodeError) as error:
                skipped += 1
                print(f"Skipping {episode_dir}: {error}", file=sys.stderr)
                continue

            if destination is not None:
                destination.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    finally:
        if destination is not None:
            destination.close()

    if destination is not None:
        temporary_output.replace(output)

    action = "Validated" if args.dry_run else "Wrote"
    print(f"{action} {written} records from {root}")
    if skipped:
        print(f"Skipped {skipped} invalid episodes", file=sys.stderr)
    if destination is not None:
        print(f"Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
