#!/usr/bin/env python3
"""Compare two videos frame-by-frame at the pixel level.

Install dependencies with: pip install opencv-python numpy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two videos frame-by-frame and pixel-by-pixel."
    )
    parser.add_argument("video_a", type=Path, help="Reference video path")
    parser.add_argument("video_b", type=Path, help="Video to compare")
    parser.add_argument(
        "--threshold",
        type=int,
        default=0,
        help="Per-channel absolute-difference threshold from 0 to 255",
    )
    parser.add_argument(
        "--output-video",
        type=Path,
        help="Optional path for an MP4 heatmap of pixel differences",
    )
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional JSON report path; defaults to stdout",
    )
    parser.add_argument(
        "--resize-second",
        action="store_true",
        help="Resize video_b to video_a resolution before comparison",
    )
    parser.add_argument(
        "--max-frames", type=int, help="Stop after comparing this many frames"
    )
    args = parser.parse_args()
    if not 0 <= args.threshold <= 255:
        parser.error("--threshold must be between 0 and 255")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    return args


def open_video(path: Path) -> cv2.VideoCapture:
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {path}")
    return capture


def video_info(capture: cv2.VideoCapture) -> dict[str, float | int]:
    return {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "declared_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }


def make_writer(path: Path, width: int, height: int, fps: float) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps if fps > 0 else 30.0, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Unable to create output video: {path}")
    return writer


def count_remaining_frames(capture: cv2.VideoCapture) -> int:
    count = 0
    while capture.read()[0]:
        count += 1
    return count


def difference_heatmap(
    difference: np.ndarray, changed_mask: np.ndarray
) -> np.ndarray:
    """Render pixel-difference strength with blue-to-red heatmap colors."""
    intensity = difference.max(axis=2)
    intensity = np.where(changed_mask, intensity, 0).astype(np.uint8)
    heatmap = cv2.applyColorMap(intensity, cv2.COLORMAP_JET)
    heatmap[intensity == 0] = (0, 0, 0)
    return heatmap


def compare(args: argparse.Namespace) -> dict[str, Any]:
    capture_a = open_video(args.video_a)
    capture_b = open_video(args.video_b)
    writer: cv2.VideoWriter | None = None
    try:
        info_a = video_info(capture_a)
        info_b = video_info(capture_b)
        size_a = (info_a["width"], info_a["height"])
        size_b = (info_b["width"], info_b["height"])
        if size_a != size_b and not args.resize_second:
            raise ValueError(
                f"Video dimensions differ: {size_a[0]}x{size_a[1]} versus "
                f"{size_b[0]}x{size_b[1]}. Use --resize-second to resize video_b."
            )
        if args.output_video:
            writer = make_writer(
                args.output_video, info_a["width"], info_a["height"], info_a["fps"]
            )

        compared_frames = 0
        changed_pixels = 0
        total_pixels = 0
        total_absolute_difference = 0
        total_squared_difference = 0
        max_absolute_difference = 0
        first_difference_frame: int | None = None
        extra_frames_a = 0
        extra_frames_b = 0

        while args.max_frames is None or compared_frames < args.max_frames:
            ok_a, frame_a = capture_a.read()
            ok_b, frame_b = capture_b.read()
            if not ok_a or not ok_b:
                if ok_a:
                    extra_frames_a = 1 + count_remaining_frames(capture_a)
                if ok_b:
                    extra_frames_b = 1 + count_remaining_frames(capture_b)
                break

            if args.resize_second and frame_b.shape[:2] != frame_a.shape[:2]:
                frame_b = cv2.resize(
                    frame_b, (frame_a.shape[1], frame_a.shape[0]), interpolation=cv2.INTER_AREA
                )

            difference = cv2.absdiff(frame_a, frame_b)
            changed_mask = np.any(difference > args.threshold, axis=2)
            frame_changed_pixels = int(np.count_nonzero(changed_mask))
            changed_pixels += frame_changed_pixels
            total_pixels += changed_mask.size
            total_absolute_difference += int(difference.sum())
            total_squared_difference += int(
                np.square(difference.astype(np.uint32)).sum(dtype=np.uint64)
            )
            max_absolute_difference = max(max_absolute_difference, int(difference.max()))
            if frame_changed_pixels and first_difference_frame is None:
                first_difference_frame = compared_frames

            if writer is not None:
                writer.write(difference_heatmap(difference, changed_mask))
            compared_frames += 1

        channel_values = total_pixels * 3
        return {
            "video_a": str(args.video_a),
            "video_b": str(args.video_b),
            "video_a_info": info_a,
            "video_b_info": info_b,
            "threshold": args.threshold,
            "resize_second": args.resize_second,
            "compared_frames": compared_frames,
            "extra_frames_in_video_a": extra_frames_a,
            "extra_frames_in_video_b": extra_frames_b,
            "first_difference_frame": first_difference_frame,
            "total_pixels_compared": total_pixels,
            "changed_pixels": changed_pixels,
            "changed_pixel_ratio": changed_pixels / total_pixels if total_pixels else 0.0,
            "mean_absolute_channel_difference": (
                total_absolute_difference / channel_values if channel_values else 0.0
            ),
            "mean_squared_channel_difference": (
                total_squared_difference / channel_values if channel_values else 0.0
            ),
            "max_absolute_channel_difference": max_absolute_difference,
            "identical": changed_pixels == 0 and extra_frames_a == 0 and extra_frames_b == 0,
        }
    finally:
        capture_a.release()
        capture_b.release()
        if writer is not None:
            writer.release()


def main() -> int:
    args = parse_args()
    try:
        result = compare(args)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    formatted = json.dumps(result, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(formatted + "\n", encoding="utf-8")
        print(f"Report written to: {args.report}")
    else:
        print(formatted)
    return 0 if result["identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
