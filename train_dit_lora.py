#!/usr/bin/env python3
"""PPU-native MiniMax-H3 Ref2VA DiT LoRA training for future-video prediction.

Independent from ``minimax_h3_infer.py``. First cache frozen conditioning,
then load only ``transformer_ref`` for LoRA training.

Manifest JSONL schema:
  {"id":"rollout-0001", "first_frame":"/data/first.png",
   "reference_video":"/data/history.mp4", "instruction":"Predict next robot view.",
   "target_video":"/data/future.mp4"}

Examples:
  CUDA_VISIBLE_DEVICES=0 python3 train_dit_lora.py --prepare-cache \
    --manifest data/train.jsonl --cache-dir cache/world \
    --model-path /lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635
  CUDA_VISIBLE_DEVICES=0 python3 train_dit_lora.py --train \
    --cache-dir cache/world --output-dir runs/world-lora \
    --model-path /lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if (ROOT / ".deps").is_dir():
    sys.path.insert(0, str(ROOT / ".deps"))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3Ref2VAPrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)
from diffusers.modular_pipelines.minimax_h3.encoders import (
    MiniMaxH3Ref2VATextEncoderStep,
    encode_vae_condition,
    get_qwen3vl_prompt_embeds,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import audio_latent_num_frames
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3ImageReference, MiniMaxH3VideoReference
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

from h3_prompt import build_prompt

FPS, AUDIO_FPS, AUDIO_CHANNELS, AUDIO_DIM = 24, 40, 2, 32
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
KEYFRAME_SEED, KEYFRAME_T = 42, 0.999
CACHE_FORMAT = "minimax-h3-ppu-world-lora-v2"
DEFAULT_TARGETS = ("to_q", "to_k", "to_v", "to_out.0")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    first_frame: Path
    reference_video: Path
    instruction: str
    target_video: Path


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-cache", action="store_true")
    mode.add_argument("--train", action="store_true")
    parser.add_argument("--model-path", type=Path, default="/lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--frames", type=int, default=124, help="Must be 17*n+5.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--text-device-map", default="auto", help='Qwen device_map; use "none" for --device.')
    parser.add_argument("--cache-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument(
        "--prompt-build-mode",
        choices=("raw", "h3_ir"),
        default="raw",
        help="Transform manifest instructions with h3_prompt.py before caching text embeddings.",
    )
    parser.add_argument(
        "--cache-shard-rank",
        type=int,
        default=int(os.environ.get("RANK", "0")),
        help="Zero-based cache shard rank; defaults to torchrun RANK.",
    )
    parser.add_argument(
        "--cache-shard-world-size",
        type=int,
        default=int(os.environ.get("WORLD_SIZE", "1")),
        help="Number of cache shards; defaults to torchrun WORLD_SIZE.",
    )
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.0)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-scheduler", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.1,
        help="Final learning-rate ratio for cosine decay, relative to --lr.",
    )
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Number of micro-batches to accumulate per optimizer update.",
    )
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable transformer gradient checkpointing to reduce activation memory.",
    )
    parser.add_argument("--dry-run", action="store_true")
    value = parser.parse_args()
    if value.prepare_cache and value.manifest is None:
        parser.error("--manifest is required with --prepare-cache")
    if value.train and value.output_dir is None:
        parser.error("--output-dir is required with --train")
    if value.height % 32 or value.width % 32:
        parser.error("--height and --width must be multiples of 32")
    if value.frames < 5 or value.frames % 17 != 5:
        parser.error("--frames must be 17*n+5 and at least 5")
    if value.gradient_accumulation_steps < 1:
        parser.error("--gradient-accumulation-steps must be at least 1")
    if value.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative")
    if value.warmup_steps > value.max_steps:
        parser.error("--warmup-steps cannot exceed --max-steps")
    if not 0.0 <= value.min_lr_ratio <= 1.0:
        parser.error("--min-lr-ratio must be between 0 and 1")
    if value.cache_shard_world_size < 1:
        parser.error("--cache-shard-world-size must be at least 1")
    if not 0 <= value.cache_shard_rank < value.cache_shard_world_size:
        parser.error("--cache-shard-rank must be in [0, --cache-shard-world-size)")
    return value


def device_for(value: argparse.Namespace) -> torch.device:
    if not (value.model_path / "transformer_ref").is_dir():
        raise FileNotFoundError(f"Missing Ref2VA transformer: {value.model_path / 'transformer_ref'}")
    if not torch.cuda.is_available():
        raise RuntimeError("No PPU is exposed through torch.cuda; set CUDA_VISIBLE_DEVICES first.")
    if value.prepare_cache and value.device == "cuda:0" and "LOCAL_RANK" in os.environ:
        value.device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
    device = torch.device(value.device)
    if device.type != "cuda":
        raise ValueError("Use a PPU device, for example --device cuda:0")
    if value.prepare_cache:
        torch.cuda.set_device(device)
    return device


def manifest(path: Path) -> list[Sample]:
    output: list[Sample] = []
    needed = {"first_frame", "reference_video", "instruction", "target_video"}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        entry = json.loads(line)
        missing = sorted(needed - entry.keys())
        if missing:
            raise ValueError(f"{path}:{line_no}: missing {', '.join(missing)}")
        item = Sample(
            str(entry.get("id", f"sample-{line_no:06d}")), Path(entry["first_frame"]), Path(entry["reference_video"]),
            str(entry["instruction"]).strip(), Path(entry["target_video"]),
        )
        if not item.instruction:
            raise ValueError(f"{path}:{line_no}: empty instruction")
        for media in (item.first_frame, item.reference_video, item.target_video):
            if not media.is_file():
                raise FileNotFoundError(f"{path}:{line_no}: media does not exist: {media}")
        output.append(item)
    if not output:
        raise ValueError(f"No samples in {path}")
    return output


def resize_video(frames: np.ndarray, count: int, height: int, width: int) -> np.ndarray:
    if frames.ndim != 4 or frames.shape[-1] != 3 or not frames.shape[0]:
        raise ValueError(f"Expected non-empty RGB frames, received {tuple(frames.shape)}")
    if frames.shape[0] < count:
        # Repeat the last frame until the clip reaches the required length.
        repeats = count - frames.shape[0]
        frames = np.concatenate([frames, np.repeat(frames[-1:], repeats, axis=0)], axis=0)
    # Use the leading contiguous clip for both Ref2VA conditioning and GT supervision.
    pixels = torch.from_numpy(np.ascontiguousarray(frames[:count])).permute(0, 3, 1, 2).float()
    pixels = F.interpolate(pixels, size=(height, width), mode="bilinear", align_corners=False)
    return pixels.clamp(0, 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def video(path: Path, count: int, height: int, width: int) -> MiniMaxH3VideoReference:
    decoded = MiniMaxH3VideoReference.from_file(str(path))
    return MiniMaxH3VideoReference(frames=resize_video(decoded.frames, count, height, width), fps=float(FPS))


def video_pixels(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(frames)).to(device).permute(3, 0, 1, 2).unsqueeze(0)


def encode_target_latents(vae: AutoencoderKLMiniMaxH3, pixel_values: torch.Tensor) -> torch.Tensor:
    """Use the VAE posterior mean for the clean rectified-flow target."""
    latent_mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    latent_std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    mean = torch.tensor(MEAN, device=pixel_values.device).view(1, -1, 1, 1, 1)
    std = torch.tensor(STD, device=pixel_values.device).view(1, -1, 1, 1, 1)
    normalized_pixels = (pixel_values.float().div(255.0) - mean) / std
    latents = vae.encode(normalized_pixels, return_dict=False)[0].mode().float().cpu()
    return (latents - latent_mean) / latent_std


def load_vae(model_path: Path, device: torch.device) -> AutoencoderKLMiniMaxH3:
    return AutoencoderKLMiniMaxH3.from_pretrained(
        str(model_path), subfolder="vae", local_files_only=True, torch_dtype=torch.float32
    ).to(device).eval()


def load_text(model_path: Path, value: argparse.Namespace, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(str(model_path / "tokenizer"), local_files_only=True)
    processor = AutoProcessor.from_pretrained(str(model_path / "processor"), local_files_only=True)
    options: dict[str, Any] = {"local_files_only": True, "torch_dtype": torch.bfloat16}
    if value.text_device_map == "none":
        encoder = Qwen3VLForConditionalGeneration.from_pretrained(str(model_path / "text_encoder"), **options).to(device)
    else:
        options["device_map"] = value.text_device_map
        encoder = Qwen3VLForConditionalGeneration.from_pretrained(str(model_path / "text_encoder"), **options)
    return tokenizer, processor, encoder.eval()


def prompt(tokenizer, processor, encoder, refs: list[Any], instruction: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    step = MiniMaxH3Ref2VATextEncoderStep()
    vision_inputs, image_counts, video_counts, timestamps = step._gather_vision_features(processor, refs, float(FPS))
    token_ids, token_tags = step._build_presentation(tokenizer, instruction, refs, image_counts, video_counts, timestamps)
    embeds = get_qwen3vl_prompt_embeds(
        encoder, processor, token_ids, vision_inputs, text_encoder_layer=50, device=device, dtype=torch.bfloat16
    )
    return embeds.squeeze(0).cpu(), torch.tensor(token_tags, dtype=torch.long)


def layout(text_tags: torch.Tensor, refs: list[Any], conditions: list[torch.Tensor], target: torch.Tensor, frames: int) -> dict[str, Any]:
    latent_frames, latent_height, latent_width = target.shape[2:]
    packed = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        text_tags, refs, conditions, [], latent_frames, latent_height, latent_width,
        audio_latent_num_frames(frames, FPS, AUDIO_FPS), (1, 2, 2), AUDIO_CHANNELS, 2, 0,
    )
    keys = ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices", "num_condition_video_rows", "num_condition_audio_rows")
    result = dict(zip(keys, packed, strict=True))
    if result["num_condition_audio_rows"]:
        raise AssertionError("Visual world-model training does not accept audio references")
    return {key: item.cpu() if isinstance(item, torch.Tensor) else int(item) for key, item in result.items()}


def cache_one(sample: Sample, destination: Path, vae, tokenizer, processor, encoder, value: argparse.Namespace, device: torch.device) -> None:
    first = Image.open(sample.first_frame).convert("RGB").resize((value.width, value.height), Image.Resampling.LANCZOS)
    reference = video(sample.reference_video, value.frames, value.height, value.width)
    target = video(sample.target_video, value.frames, value.height, value.width)
    refs = [MiniMaxH3ImageReference(image=first), reference]
    with torch.no_grad():
        first_pixels = torch.from_numpy(np.array(first, dtype=np.uint8)).to(device).permute(2, 0, 1)[None, :, None]
        first_latent = encode_vae_condition(vae, first_pixels, MEAN, STD, KEYFRAME_SEED).cpu()
        reference_latent = encode_vae_condition(vae, video_pixels(reference.frames, device), MEAN, STD, KEYFRAME_SEED).cpu()
        target_latent = encode_target_latents(vae, video_pixels(target.frames, device)).cpu()
    del first_pixels
    torch.cuda.empty_cache()
    # The official Ref2VA reference presentation is reused verbatim. The only deliberate
    # world-model choice above is resizing reference media to the target rollout canvas.
    instruction = build_prompt(sample.instruction, mode=value.prompt_build_mode)
    embeds, text_tags = prompt(tokenizer, processor, encoder, refs, instruction, device)
    conditions = [first_latent, reference_latent]
    packed = layout(text_tags, refs, conditions, target_latent, value.frames)
    target_rows = patchify_video_latents(target_latent.float(), (1, 2, 2))
    expected = packed["video_indices"].numel() - packed["num_condition_video_rows"]
    if target_rows.shape[0] != expected:
        raise ValueError(f"{sample.sample_id}: target row count {target_rows.shape[0]} != packed count {expected}")
    dtype = torch.bfloat16 if value.cache_dtype == "bf16" else torch.float32
    payload = {
        "format": CACHE_FORMAT, "sample_id": sample.sample_id, "frames": value.frames,
        "prompt_build_mode": value.prompt_build_mode,
        "condition_latents": [entry.to(dtype) for entry in conditions], "target_video_rows": target_rows.to(dtype),
        "prompt_embeds": embeds.to(dtype), **packed,
    }
    temporary = destination.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def prepare_cache(value: argparse.Namespace, device: torch.device) -> None:
    samples = manifest(value.manifest)
    shard = [
        (number, sample)
        for number, sample in enumerate(samples, 1)
        if (number - 1) % value.cache_shard_world_size == value.cache_shard_rank
    ]
    value.cache_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"cache shard {value.cache_shard_rank}/{value.cache_shard_world_size}: "
        f"{len(shard)}/{len(samples)} samples",
        flush=True,
    )
    if not shard:
        return
    vae = load_vae(value.model_path, device)
    tokenizer, processor, encoder = load_text(value.model_path, value, device)
    for number, sample in shard:
        destination = value.cache_dir / f"{number:06d}_{sample.sample_id}.pt"
        if destination.exists():
            cached = cache(destination)
            if cached.get("prompt_build_mode") == value.prompt_build_mode:
                validate(cached, value.prompt_build_mode)
                print(f"[{number}/{len(samples)}] exists {destination.name}", flush=True)
                continue
            print(f"[{number}/{len(samples)}] rebuilding {destination.name}: prompt mode changed", flush=True)
            destination.unlink()
        cache_one(sample, destination, vae, tokenizer, processor, encoder, value, device)
        print(f"[{number}/{len(samples)}] wrote {destination.name}", flush=True)
    del vae, tokenizer, processor, encoder
    gc.collect()
    torch.cuda.empty_cache()


def cache_files(directory: Path) -> list[Path]:
    files = sorted(directory.glob("*.pt"))
    if not files:
        raise FileNotFoundError(f"No cache files in {directory}; run --prepare-cache first")
    return files


def cache(path: Path) -> dict[str, Any]:
    item = torch.load(path, map_location="cpu", weights_only=True)
    if item.get("format") != CACHE_FORMAT:
        raise ValueError(f"{path} is not a compatible cache file")
    return item


def validate(item: dict[str, Any], prompt_build_mode: str | None = None) -> None:
    if prompt_build_mode is not None and item.get("prompt_build_mode") != prompt_build_mode:
        raise ValueError(
            "Cached prompt mode does not match --prompt-build-mode; rerun --prepare-cache "
            "with the requested mode."
        )
    rows = sum(patchify_video_latents(latent.float(), (1, 2, 2)).shape[0] for latent in item["condition_latents"])
    if rows != item["num_condition_video_rows"]:
        raise ValueError("Cached condition rows do not match its Ref2VA layout")
    if item["target_video_rows"].ndim != 2 or item["prompt_embeds"].ndim != 2:
        raise ValueError("Invalid cached target or prompt shape")


def shifted_sigma(uniform: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * uniform / (1 + (shift - 1) * uniform)


def attach_lora(transformer: MiniMaxH3Transformer3DModel, value: argparse.Namespace) -> list[torch.nn.Parameter]:
    for parameter in transformer.parameters():
        parameter.requires_grad_(False)
    targets = [target.strip() for target in value.targets.split(",") if target.strip()]
    transformer.add_adapter(LoraConfig(
        r=value.rank, lora_alpha=value.alpha, lora_dropout=value.dropout,
        target_modules=targets, init_lora_weights="gaussian",
    ))
    trainable = [parameter for parameter in transformer.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError(f"No LoRA layers matched {targets}")
    print(f"LoRA targets={targets}; trainable parameters={sum(p.numel() for p in trainable):,}")
    return trainable


def make_lr_scheduler(optimizer, value: argparse.Namespace):
    def scale(step: int) -> float:
        if value.warmup_steps and step < value.warmup_steps:
            return (step + 1) / value.warmup_steps
        if value.lr_scheduler == "constant":
            return 1.0
        progress = min(1.0, (step - value.warmup_steps) / max(1, value.max_steps - value.warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return value.min_lr_ratio + (1.0 - value.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def restore_lr_scheduler(scheduler, optimizer, state: dict[str, Any], step: int) -> None:
    if "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])
        return
    if step:
        scheduler.last_epoch = step
        learning_rates = scheduler.get_lr()
        for group, learning_rate in zip(optimizer.param_groups, learning_rates, strict=True):
            group["lr"] = learning_rate
        scheduler._last_lr = learning_rates


def save(output_dir: Path, transformer, optimizer, scheduler, step: int, value: argparse.Namespace) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter = {key: tensor.detach().cpu().contiguous() for key, tensor in get_peft_model_state_dict(transformer).items()}
    save_file(adapter, str(output_dir / f"adapter-{step:06d}.safetensors"), metadata={"format": "pt"})
    checkpoint = output_dir / f"checkpoint-{step:06d}.pt"
    torch.save(
        {"step": step, "adapter": adapter, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
        checkpoint,
    )
    (output_dir / "adapter_config.json").write_text(json.dumps({
        "rank": value.rank, "alpha": value.alpha, "dropout": value.dropout, "targets": value.targets,
        "lr_scheduler": value.lr_scheduler, "warmup_steps": value.warmup_steps, "min_lr_ratio": value.min_lr_ratio,
    }, indent=2) + "\n", encoding="utf-8")
    return checkpoint


class TrainingMetrics:
    """Append per-step metrics and render a loss curve without training dependencies."""

    fieldnames = (
        "step",
        "loss",
        "sigma_video",
        "learning_rate",
        "step_seconds",
        "elapsed_seconds",
    )

    def __init__(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = output_dir / "training_metrics.csv"
        is_new_file = not self.history_path.exists() or self.history_path.stat().st_size == 0
        self._file = self.history_path.open("a", newline="", encoding="utf-8", buffering=1)
        self._writer = csv.DictWriter(self._file, fieldnames=self.fieldnames)
        if is_new_file:
            self._writer.writeheader()

    def write(
        self,
        step: int,
        loss: float,
        sigma_video: float,
        learning_rate: float,
        step_seconds: float,
        elapsed_seconds: float,
    ) -> None:
        self._writer.writerow({
            "step": step,
            "loss": f"{loss:.8f}",
            "sigma_video": f"{sigma_video:.8f}",
            "learning_rate": f"{learning_rate:.10g}",
            "step_seconds": f"{step_seconds:.6f}",
            "elapsed_seconds": f"{elapsed_seconds:.6f}",
        })

    def plot_loss_curve(self) -> None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            with self.history_path.open(newline="", encoding="utf-8") as history:
                rows = list(csv.DictReader(history))
            if not rows:
                return
            steps = [int(row["step"]) for row in rows]
            losses = [float(row["loss"]) for row in rows]
            figure, axis = plt.subplots(figsize=(10, 5), dpi=150)
            axis.plot(steps, losses, label="MSE loss")
            axis.set(xlabel="Optimizer step", ylabel="Loss", title="DiT LoRA training loss")
            axis.grid(alpha=0.3)
            axis.legend()
            figure.tight_layout()
            figure.savefig(self.history_path.with_name("loss_curve.png"))
            plt.close(figure)
        except Exception as error:
            print(f"warning: loss curve unavailable: {error}", flush=True)

    def close(self) -> None:
        self._file.close()


def train(value: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(value.seed)
    torch.cuda.manual_seed_all(value.seed)
    random.seed(value.seed)
    np.random.seed(value.seed)
    files = cache_files(value.cache_dir)
    for path in files:
        validate(cache(path), value.prompt_build_mode)
    transformer = MiniMaxH3Transformer3DModel.from_pretrained(
        str(value.model_path), subfolder="transformer_ref", local_files_only=True, torch_dtype=torch.bfloat16
    ).to(device).train()
    gradient_checkpointing_enabled = value.gradient_checkpointing and hasattr(transformer, "enable_gradient_checkpointing")
    if gradient_checkpointing_enabled:
        transformer.enable_gradient_checkpointing()
    trainable = attach_lora(transformer, value)
    optimizer = torch.optim.AdamW(trainable, lr=value.lr, weight_decay=value.weight_decay)
    scheduler = make_lr_scheduler(optimizer, value)
    step_start = 0
    if value.resume:
        state = torch.load(value.resume, map_location="cpu", weights_only=False)
        set_peft_model_state_dict(transformer, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        step_start = int(state["step"])
        restore_lr_scheduler(scheduler, optimizer, state, step_start)
    print("Gradient checkpointing: " + ("enabled" if gradient_checkpointing_enabled else "disabled"), flush=True)
    print(f"Gradient accumulation steps: {value.gradient_accumulation_steps}", flush=True)
    print(
        f"LR scheduler: {value.lr_scheduler} (warmup={value.warmup_steps}, min_ratio={value.min_lr_ratio})",
        flush=True,
    )
    if value.dry_run:
        print(f"dry run successful: {len(files)} cache samples, resume step={step_start}")
        return
    metrics = TrainingMetrics(value.output_dir)
    training_started = time.perf_counter()
    for step in range(step_start + 1, value.max_steps + 1):
        step_started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        sample_id = ""
        sigma_video_value = 0.0
        for accumulation_step in range(value.gradient_accumulation_steps):
            micro_step = (step - 1) * value.gradient_accumulation_steps + accumulation_step
            if micro_step % len(files) == 0:
                random.shuffle(files)
            item = cache(files[micro_step % len(files)])
            validate(item, value.prompt_build_mode)
            condition_rows = torch.cat([
                patchify_video_latents(latent.to(device, torch.float32), (1, 2, 2)) for latent in item["condition_latents"]
            ])
            condition_rows = KEYFRAME_T * condition_rows + (1 - KEYFRAME_T) * torch.randn_like(condition_rows)
            clean_rows = item["target_video_rows"].to(device, torch.float32)
            noise_rows = torch.randn_like(clean_rows)
            uniform = torch.empty((), device=device).uniform_(0.02, 0.98)
            sigma_video = shifted_sigma(uniform, 12.0)
            video_t, audio_t = 1 - sigma_video, 0.0
            video_rows = torch.cat([condition_rows, video_t * clean_rows + sigma_video * noise_rows]).unsqueeze(0)
            audio_rows = torch.randn((item["audio_indices"].numel(), AUDIO_DIM), device=device).unsqueeze(0)
            timestep, timestep_indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
                item["video_indices"], item["audio_indices"], item["num_condition_video_rows"], item["num_condition_audio_rows"],
                item["text_indices"].numel(), float(video_t), float(audio_t), KEYFRAME_T, 1.0,
            )
            video_prediction, _ = transformer(
                hidden_states=video_rows, audio_hidden_states=audio_rows,
                encoder_hidden_states=item["prompt_embeds"].to(device).unsqueeze(0),
                timestep=timestep.to(device), timestep_indices=timestep_indices.to(device),
                token_tags=item["token_tags"].to(device), position_ids=item["position_ids"].to(device),
                video_indices=item["video_indices"].to(device), audio_indices=item["audio_indices"].to(device),
                text_indices=item["text_indices"].to(device), return_dict=False,
            )
            prediction = video_prediction[:, item["num_condition_video_rows"]:]
            loss = F.mse_loss(prediction, (clean_rows - noise_rows).to(prediction.dtype).unsqueeze(0))
            (loss / value.gradient_accumulation_steps).backward()
            accumulated_loss += loss.detach().float().item()
            sample_id = item["sample_id"]
            sigma_video_value = sigma_video.item()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize(device)
        mean_loss = accumulated_loss / value.gradient_accumulation_steps
        step_seconds = time.perf_counter() - step_started
        metrics.write(
            step,
            mean_loss,
            sigma_video_value,
            learning_rate,
            step_seconds,
            time.perf_counter() - training_started,
        )
        if step == 1 or step % value.log_every == 0:
            print(
                f"step={step} loss={mean_loss:.6f} step_time={step_seconds:.3f}s "
                f"sigma_video={sigma_video_value:.4f} sample={sample_id}",
                flush=True,
            )
        if step % value.save_every == 0 or step == value.max_steps:
            print(f"saved {save(value.output_dir, transformer, optimizer, scheduler, step, value)}", flush=True)
            metrics.plot_loss_curve()
    metrics.close()


def main() -> None:
    value = args()
    device = device_for(value)
    if not value.prepare_cache:
        train(value, device)
        return

    distributed_cache = value.cache_shard_world_size > 1 and "LOCAL_RANK" in os.environ
    if distributed_cache:
        dist.init_process_group(backend="nccl")
    try:
        prepare_cache(value, device)
        if distributed_cache:
            dist.barrier()
    finally:
        if distributed_cache and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
