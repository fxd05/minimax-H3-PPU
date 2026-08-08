#!/usr/bin/env python3
"""Multi-PPU DDP training entrypoint for the MiniMax-H3 Ref2VA DiT LoRA.

Prepare the frozen cache once with train_dit_lora.py, then launch this script with:

  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    train_dit_lora_ddp.py --train --cache-dir cache/worldarena_lora_v2 \
    --output-dir runs/worldarena_lora_ddp

All training arguments are inherited from train_dit_lora.py. This entrypoint only
supports --train: cache creation uses large frozen VAE/text components and should
remain a single-PPU job to avoid duplicate cache writes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

import train_dit_lora as base


def monitor_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--metrics-every", type=int)
    parser.add_argument("--preview-every", type=int, default=0)
    parser.add_argument("--preview-prompt-file", type=Path)
    parser.add_argument("--preview-reference", action="append", default=[], metavar="TYPE:PATH")
    parser.add_argument("--preview-steps", type=int, default=30)
    parser.add_argument("--preview-device", default="cuda")
    parser.add_argument("--preview-output-dir", type=Path)
    monitor, remaining = parser.parse_known_args(); sys.argv = [sys.argv[0], *remaining]
    value = base.args(); monitor.metrics_every = monitor.metrics_every or value.log_every
    if monitor.metrics_every < 1 or monitor.preview_every < 0: parser.error("invalid monitor interval")
    if monitor.preview_every and (monitor.preview_prompt_file is None or not monitor.preview_reference): parser.error("preview requires --preview-prompt-file and --preview-reference")
    return value, monitor


@dataclass(frozen=True)
class Runtime:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def setup_runtime(value) -> Runtime:
    # Reuse the base trainer's model/runtime validation before selecting rank-local PPU.
    base.device_for(value)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size < 2:
        raise ValueError("Launch multi-PPU training with torchrun --nproc_per_node=<number-of-PPUs>.")
    if "RANK" not in os.environ or "LOCAL_RANK" not in os.environ:
        raise ValueError("torchrun must provide RANK and LOCAL_RANK.")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if local_rank >= torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} exceeds the {torch.cuda.device_count()} visible PPU(s); "
            "set CUDA_VISIBLE_DEVICES before torchrun."
        )
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return Runtime(rank=rank, local_rank=local_rank, world_size=world_size, device=torch.device(f"cuda:{local_rank}"))


def unwrap(model: DistributedDataParallel) -> torch.nn.Module:
    return model.module


def average_loss(loss: torch.Tensor, runtime: Runtime) -> float:
    value = loss.detach().float()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return (value / runtime.world_size).item()


def save_checkpoint(value, model: DistributedDataParallel, optimizer, step: int, runtime: Runtime) -> None:
    # Synchronize the small LoRA-only checkpoint; never serialize the frozen 33B base model.
    dist.barrier()
    if runtime.is_main:
        path = base.save(value.output_dir, unwrap(model), optimizer, step, value)
        print(f"saved {path}", flush=True)
    dist.barrier()


def save_metric(output_dir, step, loss, sigma, lr, elapsed):
    output_dir.mkdir(parents=True, exist_ok=True); item={"timestamp":datetime.now().astimezone().isoformat(timespec="seconds"),"step":step,"loss":loss,"sigma_video":sigma,"learning_rate":lr,"elapsed_seconds":round(elapsed,3)}
    with (output_dir / "training_metrics.jsonl").open("a", encoding="utf-8") as h: h.write(json.dumps(item, ensure_ascii=False)+"\n")
    history=output_dir / "loss_history.csv"; fresh=not history.exists()
    with history.open("a", newline="", encoding="utf-8") as h:
        w=csv.DictWriter(h, fieldnames=("step","loss","sigma_video","learning_rate","elapsed_seconds")); fresh and w.writeheader(); w.writerow({k:item[k] for k in w.fieldnames})
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        with history.open(newline="", encoding="utf-8") as h: rows=list(csv.DictReader(h))
        x,y=zip(*((int(row["step"]),float(row["loss"])) for row in rows)); fig,ax=plt.subplots(figsize=(10,5),dpi=150); ax.plot(x,y,label="MSE loss"); ax.set(xlabel="Optimizer step",ylabel="Loss",title="DiT LoRA training loss"); ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(output_dir / "loss_curve.png"); plt.close(fig)
    except Exception as error: print(f"warning: loss curve unavailable: {error}", flush=True)


def save_preview(value, monitor, step):
    directory=monitor.preview_output_dir or value.output_dir / "previews"; directory.mkdir(parents=True,exist_ok=True); output=directory / f"step-{step:06d}.mp4"
    command=[sys.executable,str(ROOT / "minimax_h3_infer.py"),"--task","ref2va","--model-path",str(value.model_path),"--lora-path",str(value.output_dir / f"adapter-{step:06d}.safetensors"),"--output",str(output),"--frames",str(value.frames),"--height",str(value.height),"--width",str(value.width),"--steps",str(monitor.preview_steps),"--device",monitor.preview_device,"--prompt-file",str(monitor.preview_prompt_file)]
    for ref in monitor.preview_reference: command.extend(["--reference",ref])
    result=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,check=False); log=directory / f"step-{step:06d}.log"; log.write_text(result.stdout+"\n--- stderr ---\n"+result.stderr,encoding="utf-8")
    print(f"saved preview {output}" if not result.returncode and output.is_file() else f"warning: preview failed at step {step}; inspect {log}",flush=True)


def train(value, monitor, runtime: Runtime) -> None:
    if value.prepare_cache:
        raise ValueError("Use train_dit_lora.py --prepare-cache on one PPU before DDP training.")

    files = base.cache_files(value.cache_dir)
    if len(files) < runtime.world_size:
        raise ValueError(
            f"Need at least {runtime.world_size} cached samples for DDP, found {len(files)} in {value.cache_dir}."
        )
    base.validate(base.cache(files[0]))

    # Identical LoRA initialization on every rank; DDP then broadcasts rank 0 parameters.
    torch.manual_seed(value.seed)
    torch.cuda.manual_seed_all(value.seed)
    random.seed(value.seed)
    np.random.seed(value.seed)
    transformer = base.MiniMaxH3Transformer3DModel.from_pretrained(
        str(value.model_path), subfolder="transformer_ref", local_files_only=True, torch_dtype=torch.bfloat16
    ).to(runtime.device).train()
    gradient_checkpointing_enabled = value.gradient_checkpointing and hasattr(transformer, "enable_gradient_checkpointing")
    if gradient_checkpointing_enabled:
        transformer.enable_gradient_checkpointing()
    trainable = base.attach_lora(transformer, value)
    optimizer = torch.optim.AdamW(trainable, lr=value.lr, weight_decay=value.weight_decay)

    step_start = 0
    if value.resume:
        state = torch.load(value.resume, map_location="cpu", weights_only=False)
        base.set_peft_model_state_dict(transformer, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        step_start = int(state["step"])

    model = DistributedDataParallel(
        transformer,
        device_ids=[runtime.local_rank],
        output_device=runtime.local_rank,
        broadcast_buffers=False,
        # Video-only targets may leave some audio-path LoRA operations unused on a given backward pass.
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
    )
    if runtime.is_main:
        print(f"Gradient checkpointing: {'enabled' if gradient_checkpointing_enabled else 'disabled'}", flush=True)
        print(f"Gradient accumulation steps: {value.gradient_accumulation_steps}", flush=True)
    if value.dry_run:
        if runtime.is_main:
            print(f"DDP dry run successful: world_size={runtime.world_size}, cache samples={len(files)}, resume step={step_start}")
        dist.barrier()
        return

    # Per-rank noise must differ; the Python shuffle seed stays shared for identical cache ordering.
    torch.manual_seed(value.seed + runtime.rank)
    torch.cuda.manual_seed_all(value.seed + runtime.rank)
    np.random.seed(value.seed + runtime.rank)
    random.seed(value.seed)
    steps_per_epoch = math.ceil(len(files) / runtime.world_size)
    training_started = time.monotonic()

    for step in range(step_start + 1, value.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = torch.zeros((), device=runtime.device)
        sample_id = ""
        sigma_video_value = 0.0
        for accumulation_step in range(value.gradient_accumulation_steps):
            micro_step = (step - 1) * value.gradient_accumulation_steps + accumulation_step
            if micro_step % steps_per_epoch == 0:
                random.shuffle(files)
            local_index = ((micro_step % steps_per_epoch) * runtime.world_size + runtime.rank) % len(files)
            item = base.cache(files[local_index])
            base.validate(item)

            condition_rows = torch.cat(
                [base.patchify_video_latents(latent.to(runtime.device, torch.float32), (1, 2, 2)) for latent in item["condition_latents"]]
            )
            condition_rows = base.KEYFRAME_T * condition_rows + (1 - base.KEYFRAME_T) * torch.randn_like(condition_rows)
            clean_rows = item["target_video_rows"].to(runtime.device, torch.float32)
            noise_rows = torch.randn_like(clean_rows)
            uniform = torch.empty((), device=runtime.device).uniform_(0.02, 0.98)
            sigma_video = base.shifted_sigma(uniform, 12.0)
            sigma_audio = base.shifted_sigma(uniform, 3.0)
            video_t, audio_t = 1 - sigma_video, 1 - sigma_audio
            video_rows = torch.cat([condition_rows, video_t * clean_rows + sigma_video * noise_rows]).unsqueeze(0)
            audio_rows = torch.randn((item["audio_indices"].numel(), base.AUDIO_DIM), device=runtime.device).unsqueeze(0)
            timestep, timestep_indices = base.MiniMaxH3SetTimestepsStep.build_row_timesteps(
                item["video_indices"],
                item["audio_indices"],
                item["num_condition_video_rows"],
                item["num_condition_audio_rows"],
                item["text_indices"].numel(),
                float(video_t),
                float(audio_t),
                base.KEYFRAME_T,
                1.0,
            )
            sync_context = model.no_sync() if accumulation_step + 1 < value.gradient_accumulation_steps else nullcontext()
            with sync_context:
                video_prediction, _ = model(
                    hidden_states=video_rows,
                    audio_hidden_states=audio_rows,
                    encoder_hidden_states=item["prompt_embeds"].to(runtime.device).unsqueeze(0),
                    timestep=timestep.to(runtime.device),
                    timestep_indices=timestep_indices.to(runtime.device),
                    token_tags=item["token_tags"].to(runtime.device),
                    position_ids=item["position_ids"].to(runtime.device),
                    video_indices=item["video_indices"].to(runtime.device),
                    audio_indices=item["audio_indices"].to(runtime.device),
                    text_indices=item["text_indices"].to(runtime.device),
                    return_dict=False,
                )
                prediction = video_prediction[:, item["num_condition_video_rows"] :]
                loss = F.mse_loss(prediction, (clean_rows - noise_rows).to(prediction.dtype).unsqueeze(0))
                (loss / value.gradient_accumulation_steps).backward()
            accumulated_loss += loss.detach().float()
            sample_id = item["sample_id"]
            sigma_video_value = sigma_video.item()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if step == 1 or step % monitor.metrics_every == 0:
            mean_loss = average_loss(accumulated_loss / value.gradient_accumulation_steps, runtime)
            if runtime.is_main:
                save_metric(value.output_dir, step, mean_loss, sigma_video_value, optimizer.param_groups[0]["lr"], time.monotonic() - training_started)
                print(
                    f"step={step} loss={mean_loss:.6f} sigma_video={sigma_video_value:.4f} "
                    f"sample={sample_id} world_size={runtime.world_size}",
                    flush=True,
                )
        preview_due = monitor.preview_every and step % monitor.preview_every == 0
        if step % value.save_every == 0 or step == value.max_steps or preview_due:
            save_checkpoint(value, model, optimizer, step, runtime)
            if preview_due and runtime.is_main:
                save_preview(value, monitor, step)


def main() -> int:
    value, monitor = monitor_args()
    runtime: Runtime | None = None
    try:
        runtime = setup_runtime(value)
        train(value, monitor, runtime)
        return 0
    finally:
        if runtime is not None and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
