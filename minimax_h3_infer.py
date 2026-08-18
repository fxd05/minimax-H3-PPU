#!/usr/bin/env python3
"""Run MiniMax-H3 text, keyframe, or reference audio-video generation."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
LOCAL_DEPS = PROJECT_ROOT / ".deps"
if LOCAL_DEPS.is_dir():
    sys.path.insert(0, str(LOCAL_DEPS))

import torch
from diffusers import ComponentsManager, ModularPipeline
from diffusers.modular_pipelines.minimax_h3 import (
    MiniMaxH3AudioReference,
    MiniMaxH3ImageReference,
    MiniMaxH3VideoReference,
)
from diffusers.utils import load_image
from diffusers.utils.export_utils import encode_video
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file as load_safetensors

from h3_prompt import build_prompt as build_ref2va_prompt

DEFAULT_MODEL_PATH = Path("/lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635")
FPS = 24
OUTPUT_KEYS = ["videos", "audio", "sampling_rate"]
MAX_ALIGNED_FRAMES = 345


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("t2va", "fl2va", "ref2va"), default="t2va")
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--prompt", help="H3 Context-IR prompt used for generation.")
    prompt_group.add_argument("--prompt-file", type=Path, help="UTF-8 text file containing the H3 Context-IR prompt.")
    parser.add_argument(
        "--prompt-build-mode",
        choices=("raw", "h3_ir"),
        default="raw",
        help="Transform the input prompt with h3_prompt.py before generation; defaults to raw input.",
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument(
        "--frames",
        "--num-frames",
        dest="frames",
        type=int,
        help="Total generated video frames. Must be 17*n+5 and between 5 and 345; overrides --duration.",
    )
    parser.add_argument("--height", type=int,default=480)
    parser.add_argument("--width", type=int,default=640)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--reserve-memory", default="12GB")
    parser.add_argument(
        "--lora-path",
        "--finetune-checkpoint",
        dest="lora_path",
        type=Path,
        help="Ref2VA LoRA adapter (.safetensors) or training checkpoint (.pt) from train_dit_lora.py.",
    )
    parser.add_argument(
        "--lora-config",
        type=Path,
        help="LoRA configuration JSON; defaults to adapter_config.json next to --lora-path.",
    )
    parser.add_argument("--image", type=Path, help="First keyframe for fl2va.")
    parser.add_argument("--last-image", type=Path, help="Last keyframe for fl2va.")
    parser.add_argument(
        "--reference", action="append", default=[], metavar="TYPE:PATH", help="ref2va media input; may be repeated."
    )
    parser.add_argument("--check", action="store_true", help="Validate model and runtime without loading weights.")
    return parser.parse_args()


def validate_runtime(model_path: Path) -> None:
    required = ("modular_model_index.json", "FL2VA/model_index.json", "Ref2VA/model_index.json")
    missing = [str(model_path / item) for item in required if not (model_path / item).is_file()]
    if missing:
        raise FileNotFoundError("Model files are missing:\n" + "\n".join(missing))
    if not torch.cuda.is_available():
        raise RuntimeError("No PPU is exposed through torch.cuda.")


def requested_frames(duration: float, frames: int | None) -> int:
    if frames is not None:
        if not 5 <= frames <= MAX_ALIGNED_FRAMES or frames % 17 != 5:
            raise ValueError("--frames must be 17*n+5 and between 5 and 345.")
        return frames
    if not 5.0 <= duration <= 15.0:
        raise ValueError("--duration must be between 5 and 15 seconds.")
    frames = round(duration * FPS)
    chunks = max(1, (frames - 5 + 16) // 17)
    aligned = chunks * 17 + 5
    if aligned > MAX_ALIGNED_FRAMES:
        raise ValueError("The requested duration rounds above the 345-frame H3 limit; use --duration <= 14.375.")
    return aligned


def build_references(items: list[str], max_video_frames: int) -> list[object]:
    factories = {
        "image": MiniMaxH3ImageReference,
        "video": MiniMaxH3VideoReference,
        "audio": MiniMaxH3AudioReference,
    }
    references: list[object] = []
    for item in items:
        kind, separator, path_text = item.partition(":")
        path = Path(path_text)
        if not separator or kind not in factories or not path.is_file():
            raise ValueError(f"Invalid --reference {item!r}; use image:PATH, video:PATH, or audio:PATH.")
        reference = factories[kind].from_file(str(path))
        if kind == "video" and reference.frames.shape[0] > max_video_frames:
            original_frames = reference.frames.shape[0]
            reference = MiniMaxH3VideoReference(
                frames=reference.frames[:max_video_frames],
                fps=reference.fps,
            )
            print(
                f"Trimmed video reference {path} from {original_frames} to {max_video_frames} frames.",
                flush=True,
            )
        references.append(reference)
    return references


def resolve_prompt(args: argparse.Namespace) -> str:
    if args.prompt_file:
        if not args.prompt_file.is_file():
            raise FileNotFoundError(f"Prompt file does not exist: {args.prompt_file}")
        prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    else:
        prompt = args.prompt
    if not prompt:
        raise ValueError("Provide --prompt or a non-empty UTF-8 --prompt-file.")
    return build_ref2va_prompt(prompt, mode=args.prompt_build_mode)


def build_request(args: argparse.Namespace) -> dict[str, object]:
    if (args.height is None) != (args.width is None):
        raise ValueError("--height and --width must be provided together.")
    if args.height is not None and (args.height % 32 or args.width % 32):
        raise ValueError("--height and --width must each be multiples of 32.")
    frames = requested_frames(args.duration, args.frames)
    request: dict[str, object] = {
        "prompt": resolve_prompt(args),
        "num_frames": frames,
        "num_inference_steps": args.steps,
        "generator": torch.Generator().manual_seed(args.seed),
        "output": OUTPUT_KEYS,
    }
    if args.height is not None:
        request["height"] = args.height
        request["width"] = args.width
    if args.task == "fl2va":
        if args.reference:
            raise ValueError("--reference is only supported by --task ref2va.")
        if args.image:
            request["image"] = load_image(str(args.image))
        if args.last_image:
            request["last_image"] = load_image(str(args.last_image))
    elif args.task == "ref2va":
        if args.image or args.last_image:
            raise ValueError("--image and --last-image are only supported by --task fl2va.")
        request["references"] = build_references(args.reference, frames)
    elif args.image or args.last_image or args.reference:
        raise ValueError("t2va accepts text only; use fl2va or ref2va for media conditioning.")
    return request


def load_local_components(pipeline: ModularPipeline, model_path: Path) -> None:
    for name, spec in pipeline._component_specs.items():
        if spec.pretrained_model_name_or_path:
            pipeline._component_specs[name] = replace(spec, pretrained_model_name_or_path=str(model_path))
    pipeline.load_components(dtype=torch.bfloat16, local_files_only=True)


def load_pipeline(model_path: Path, workflow: str, device: str, reserve_memory: str) -> ModularPipeline:
    manager = ComponentsManager()
    manager.enable_auto_cpu_offload(device=device, memory_reserve_margin=reserve_memory)
    pipeline = ModularPipeline.from_pretrained(str(model_path), workflow=workflow, components_manager=manager)
    load_local_components(pipeline, model_path)
    return pipeline


def load_lora_state(path: Path) -> dict[str, torch.Tensor]:
    if not path.is_file():
        raise FileNotFoundError(f"LoRA checkpoint does not exist: {path}")
    if path.suffix == ".safetensors":
        return load_safetensors(str(path), device="cpu")
    state: Any = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or not isinstance(state.get("adapter"), dict):
        raise ValueError("Unsupported LoRA checkpoint; expected adapter-*.safetensors or checkpoint-*.pt from train_dit_lora.py.")
    return state["adapter"]


def load_lora_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"LoRA configuration does not exist: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid LoRA configuration JSON: {path}") from error
    required = ("rank", "alpha", "dropout", "targets")
    missing = [name for name in required if name not in config]
    if missing:
        raise ValueError(f"LoRA configuration is missing: {', '.join(missing)}")
    return config


def load_finetuned_lora(pipeline: ModularPipeline, args: argparse.Namespace) -> None:
    if args.lora_path is None:
        return
    if args.task != "ref2va":
        raise ValueError("The train_dit_lora.py checkpoint is trained for Ref2VA; use --task ref2va with --lora-path.")
    config_path = args.lora_config or args.lora_path.parent / "adapter_config.json"
    config = load_lora_config(config_path)
    targets = [target.strip() for target in str(config["targets"]).split(",") if target.strip()]
    if not targets:
        raise ValueError("LoRA configuration has no target modules.")
    transformer = pipeline.transformer_ref
    if transformer is None:
        raise RuntimeError("Ref2VA transformer was not loaded; cannot apply the LoRA checkpoint.")
    transformer.add_adapter(
        LoraConfig(
            r=int(config["rank"]),
            lora_alpha=float(config["alpha"]),
            lora_dropout=float(config["dropout"]),
            target_modules=targets,
            inference_mode=True,
        )
    )
    incompatible = set_peft_model_state_dict(transformer, load_lora_state(args.lora_path))
    if incompatible.unexpected_keys:
        raise ValueError(f"LoRA checkpoint has unexpected keys: {sorted(incompatible.unexpected_keys)}")
    print(f"Loaded Ref2VA LoRA: {args.lora_path} (config: {config_path})")


def save_results(results: dict[str, object], destination: Path) -> None:
    encode_video(
        results["videos"][0],
        fps=FPS,
        output_path=str(destination),
        audio=results["audio"][0],
        audio_sample_rate=results["sampling_rate"],
    )


def run_inference(pipeline: ModularPipeline, args: argparse.Namespace, destination: Path) -> None:
    save_results(pipeline(**build_request(args)), destination)


def main() -> None:
    args = parse_args()
    if args.lora_path is not None and args.task != "ref2va":
        raise ValueError("The train_dit_lora.py checkpoint is trained for Ref2VA; use --task ref2va with --lora-path.")
    validate_runtime(args.model_path)
    if args.check:
        pipeline = ModularPipeline.from_pretrained(str(args.model_path), workflow=args.task)
        print(f"Runtime ready: {torch.cuda.device_count()} PPU(s), workflow={args.task}")
        print(f"Pipeline class: {pipeline.__class__.__name__}")
        return
    destination = args.output or PROJECT_ROOT / "output" / (
        f"minimax_h3_{args.task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    pipeline = load_pipeline(args.model_path, args.task, args.device, args.reserve_memory)
    load_finetuned_lora(pipeline, args)
    run_inference(pipeline, args, destination)
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
