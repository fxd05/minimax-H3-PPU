#!/usr/bin/env python3
"""Run MiniMax-H3 ref2va inference over episode directories with persistent PPU workers."""

from __future__ import annotations

import argparse
import contextlib
import multiprocessing as mp
import os
import queue
import shlex
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path("/root/aloha-agilex_clean_50/aloha-agilex_clean_50")
DEFAULT_MODEL_PATH = Path("/lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635")


@dataclass(frozen=True)
class Job:
    name: str
    image: Path
    trajectory: Path
    output: Path
    log: Path


@dataclass(frozen=True)
class WorkerConfig:
    model_path: str
    prompt_file: str
    prompt: str
    prompt_build_mode: str
    duration: float
    height: int
    width: int
    steps: int
    seed: int
    reserve_memory: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--prompt-file", type=Path, default=PROJECT_ROOT / "prompt.txt")
    parser.add_argument(
        "--prompt-build-mode",
        choices=("raw", "h3_ir"),
        default="raw",
        help="Transform the prompt with h3_prompt.py before Ref2VA generation; defaults to raw input.",
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "ref2va_batch")
    parser.add_argument("--gpus", default="0,1", help="Physical PPU indices, separated by commas.")
    parser.add_argument("--episodes", help="Comma-separated episode names to run, for example: episode0,episode17.")
    parser.add_argument("--limit", type=int, help="Run at most this many selected episodes.")
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reserve-memory", default="12GB")
    parser.add_argument("--overwrite", action="store_true", help="Run episodes even when a non-empty output MP4 exists.")
    parser.add_argument("--dry-run", action="store_true", help="Print scheduled commands without starting workers.")
    return parser.parse_args()


def episode_sort_key(path: Path) -> tuple[int, str]:
    suffix = path.name.removeprefix("episode")
    return (int(suffix), path.name) if suffix.isdigit() else (sys.maxsize, path.name)


def parse_gpus(value: str) -> list[str]:
    gpus = [item.strip() for item in value.split(",") if item.strip()]
    if not gpus or any(not item.isdigit() for item in gpus):
        raise ValueError("--gpus must be a non-empty comma-separated list of non-negative PPU indices.")
    if len(set(gpus)) != len(gpus):
        raise ValueError("--gpus cannot contain duplicate PPU indices.")
    return gpus


def discover_jobs(args: argparse.Namespace) -> list[Job]:
    dataset_root = args.dataset_root.expanduser().resolve()
    prompt_file = args.prompt_file.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")
    if not args.model_path.expanduser().resolve().is_dir():
        raise FileNotFoundError(f"Model path does not exist: {args.model_path}")
    if not prompt_file.is_file():
        raise FileNotFoundError(f"Prompt file does not exist: {prompt_file}")
    selected = set(args.episodes.split(",")) if args.episodes else None
    jobs: list[Job] = []
    for episode in sorted((item for item in dataset_root.iterdir() if item.is_dir()), key=episode_sort_key):
        if selected is not None and episode.name not in selected:
            continue
        image = episode / "frame.png"
        trajectory = episode / "traj_maps.mp4"
        if not image.is_file() or not trajectory.is_file():
            print(f"Skipping {episode.name}: missing frame.png or traj_maps.mp4", file=sys.stderr)
            continue
        jobs.append(
            Job(
                name=episode.name,
                image=image,
                trajectory=trajectory,
                output=output_dir / f"{episode.name}.mp4",
                log=output_dir / "logs" / f"{episode.name}.log",
            )
        )
    if selected is not None:
        found = {job.name for job in jobs}
        missing = sorted(selected - found)
        if missing:
            raise FileNotFoundError(f"Selected episodes are unavailable: {', '.join(missing)}")
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be at least 1.")
        jobs = jobs[: args.limit]
    if not jobs:
        raise RuntimeError("No runnable episodes found.")
    return jobs


def command_for(job: Job, args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        str(PROJECT_ROOT / "minimax_h3_infer.py"),
        "--task",
        "ref2va",
        "--duration",
        str(args.duration),
        "--height",
        str(args.height),
        "--width",
        str(args.width),
        "--steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--device",
        "cuda:0",
        "--reserve-memory",
        args.reserve_memory,
        "--prompt-file",
        str(Path(args.prompt_file).expanduser().resolve()),
        "--prompt-build-mode",
        args.prompt_build_mode,
        "--reference",
        f"image:{job.image}",
        "--reference",
        f"video:{job.trajectory}",
        "--output",
        str(job.output),
    ]


def build_request_args(job: Job, config: WorkerConfig) -> argparse.Namespace:
    return argparse.Namespace(
        task="ref2va",
        prompt=config.prompt,
        prompt_file=None,
        prompt_build_mode=config.prompt_build_mode,
        duration=config.duration,
        frames=None,
        height=config.height,
        width=config.width,
        steps=config.steps,
        seed=config.seed,
        image=None,
        last_image=None,
        reference=[f"image:{job.image}", f"video:{job.trajectory}"],
    )


def temporary_output_path(output: Path) -> Path:
    return output.with_name(f".{output.stem}.partial.mp4")


def worker_main(gpu: str, jobs: mp.queues.Queue, events: mp.queues.Queue, config: WorkerConfig) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["PYTHONUNBUFFERED"] = "1"
    try:
        from minimax_h3_infer import build_request, load_pipeline, run_inference

        pipeline = load_pipeline(Path(config.model_path), "ref2va", "cuda:0", config.reserve_memory)
    except BaseException:
        events.put(("worker_error", gpu, None, traceback.format_exc()))
        return
    events.put(("ready", gpu, None, ""))
    while True:
        job = jobs.get()
        if job is None:
            events.put(("worker_stopped", gpu, None, ""))
            return
        try:
            job.output.parent.mkdir(parents=True, exist_ok=True)
            job.log.parent.mkdir(parents=True, exist_ok=True)
            partial_output = temporary_output_path(job.output)
            partial_output.unlink(missing_ok=True)
            events.put(("started", gpu, job.name, ""))
            with job.log.open("w", encoding="utf-8") as log_file:
                log_file.write(f"CUDA_VISIBLE_DEVICES={gpu}\n{shlex.join(command_for(job, argparse.Namespace(**config.__dict__)))}\n\n")
                with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
                    run_inference(pipeline, build_request_args(job, config), partial_output)
            partial_output.replace(job.output)
            events.put(("completed", gpu, job.name, ""))
        except BaseException:
            with job.log.open("a", encoding="utf-8") as log_file:
                traceback.print_exc(file=log_file)
            events.put(("failed", gpu, job.name, traceback.format_exc()))


def stop_workers(workers: list[mp.Process]) -> None:
    for worker in workers:
        if worker.is_alive():
            worker.terminate()
    for worker in workers:
        worker.join()


def run_jobs(jobs: list[Job], gpus: list[str], config: WorkerConfig) -> int:
    context = mp.get_context("spawn")
    job_queue = context.Queue()
    event_queue = context.Queue()
    workers = [context.Process(target=worker_main, args=(gpu, job_queue, event_queue, config), name=f"minimax-h3-ppu-{gpu}") for gpu in gpus]
    for worker in workers:
        worker.start()
    ready = set(gpus)
    try:
        while ready:
            event, gpu, _, details = event_queue.get()
            if event == "worker_error":
                print(f"[PPU {gpu}] pipeline initialization failed:\n{details}", file=sys.stderr)
                stop_workers(workers)
                return 1
            if event == "ready":
                ready.remove(gpu)
                print(f"[PPU {gpu}] pipeline ready", flush=True)
        for job in jobs:
            job_queue.put(job)
        for _ in workers:
            job_queue.put(None)
        completed = 0
        failed: list[str] = []
        while completed + len(failed) < len(jobs):
            event, gpu, name, details = event_queue.get()
            if event == "started":
                print(f"[PPU {gpu}] starting {name}", flush=True)
            elif event == "completed":
                completed += 1
                print(f"[PPU {gpu}] completed {name}", flush=True)
            elif event == "failed":
                failed.append(name)
                print(f"[PPU {gpu}] failed {name}; see its log\n{details}", file=sys.stderr, flush=True)
            elif event == "worker_error":
                print(f"[PPU {gpu}] worker stopped unexpectedly:\n{details}", file=sys.stderr)
                stop_workers(workers)
                return 1
        for worker in workers:
            worker.join()
    except KeyboardInterrupt:
        print("Stopping persistent PPU workers...", file=sys.stderr, flush=True)
        stop_workers(workers)
        return 130
    if failed:
        print(f"Completed {completed} episode(s); failed {len(failed)}: {', '.join(sorted(failed, key=lambda name: episode_sort_key(Path(name))))}", file=sys.stderr)
        return 1
    print(f"Completed {completed} episode(s).")
    return 0


def main() -> int:
    args = parse_args()
    try:
        gpus = parse_gpus(args.gpus)
        jobs = discover_jobs(args)
        prompt = args.prompt_file.expanduser().resolve().read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError("Prompt file is empty.")
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    skipped = [job for job in jobs if job.output.is_file() and job.output.stat().st_size > 0 and not args.overwrite]
    runnable = [job for job in jobs if job not in skipped]
    print(f"Selected {len(jobs)} episode(s); skipped {len(skipped)} completed output(s); scheduled {len(runnable)}.")
    for job in skipped:
        print(f"Skipping completed output: {job.name}")
    if args.dry_run:
        for index, job in enumerate(runnable):
            gpu = gpus[index % len(gpus)]
            print(f"CUDA_VISIBLE_DEVICES={gpu} {shlex.join(command_for(job, args))}")
        return 0
    if not runnable:
        return 0
    config = WorkerConfig(
        model_path=str(args.model_path.expanduser().resolve()),
        prompt_file=str(Path(args.prompt_file).expanduser().resolve()),
        prompt=prompt,
        prompt_build_mode=args.prompt_build_mode,
        duration=args.duration,
        height=args.height,
        width=args.width,
        steps=args.steps,
        seed=args.seed,
        reserve_memory=args.reserve_memory,
    )
    return run_jobs(runnable, gpus, config)


if __name__ == "__main__":
    raise SystemExit(main())
