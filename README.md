# MiniMax-H3 PPU inference

The project uses the local checkpoint `/lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635` and stores its H3-only Python dependencies under `.deps/`. It does not replace the Ali PPU `torch`, `vllm`, or system `diffusers` packages.

## Install

```bash
cd /root/minimax-H3-PPU
bash install_dependencies.sh
```

The installer exports the specified proxy variables before accessing the network. It checks out fixed Diffusers and Transformers commits, then installs `peft==0.18.0` and other H3-only dependencies inside `.deps/`; it does not replace the Ali PPU system packages. `peft==0.18.0` is pinned because it is compatible with the checked-out Transformers revision and meets the local Diffusers requirement.

## Validate

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 minimax_h3_infer.py --task t2va --check
```

## Generate

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 minimax_h3_infer.py \
  --task t2va --duration 5 --height 544 --width 960 \
  --prompt 'integrated_multimodal_description: A red fox trots through a snowy pine forest. overall_soundscape: Soft snow crunches under the fox.'
```

Use `--frames` (or `--num-frames`) to set the total generated video frames exactly. H3 requires a value of `17 * n + 5`, from 5 through 345; this setting overrides `--duration`:

```bash
CUDA_VISIBLE_DEVICES=0 python3 minimax_h3_infer.py \
  --task ref2va --frames 124 --height 352 --width 640 \
  --prompt-file prompt.txt \
  --reference image:/data/current.png \
  --reference video:/data/history.mp4
```

For a long Context-IR prompt, save it as UTF-8 text and pass its file path instead:

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 minimax_h3_infer.py \
  --task t2va --duration 5 --height 544 --width 960 \
  --prompt-file prompts/fox.txt
```

For keyframes, use `--task fl2va --image first.png --last-image last.png`. For multimodal references, use `--task ref2va` with ordered `--reference image:PATH`, `--reference video:PATH`, and/or `--reference audio:PATH` options. Output is an MP4 under `output/` unless `--output` is given.

`--duration` accepts 5–15 seconds and aligns the frame count to H3's `17 * n + 5` VAE constraint. With the current H3 blocks, requests above `14.375` seconds round beyond the supported 345-frame limit and are rejected before weights load. CPU auto-offload is enabled by default with a 12GB device-memory reserve. Set `CUDA_VISIBLE_DEVICES` to PPUs you own, then use `--device cuda:0` (or another visible index) if needed.

## Batch ref2va

Run all discoverable `episode*` directories with one persistent worker per PPU. Each worker loads the H3 pipeline once, then processes its assigned episodes sequentially. Each episode must contain `frame.png` and `traj_maps.mp4`.

```bash
python3 batch_ref2va.py --dry-run
python3 batch_ref2va.py --gpus 0,1
```

Outputs are written atomically to `output/ref2va_batch/episodeN.mp4`; per-episode logs are in `output/ref2va_batch/logs/`. Existing non-empty outputs are skipped, so rerunning the command resumes unfinished episodes without mistaking an interrupted partial render for a completed video. Use `--overwrite` to regenerate them.

Run selected episodes or a short test batch with:

```bash
python3 batch_ref2va.py --episodes episode0,episode1
python3 batch_ref2va.py --limit 2
```

The launcher sets `CUDA_VISIBLE_DEVICES` independently for every worker and always passes `--device cuda:0`: inside each worker, `cuda:0` maps to that worker's one visible physical PPU.

## World-model DiT LoRA training

`train_dit_lora.py` is an independent training path for **first frame + reference video + instruction → future video** data. It targets the installed PPU runtime and leaves `minimax_h3_infer.py`, the inference workflows, and `.deps/` unchanged.

The script fine-tunes the `Ref2VA` DiT with PEFT LoRA on its attention projections (`to_q`, `to_k`, `to_v`, and `to_out.0`) and uses MiniMax-H3's own Ref2VA packing, text presentation, visual-condition noise level, and shifted flow-matching schedule.

### Training manifest

Create a UTF-8 JSONL file with one sample per line:

```json
{"id":"rollout-0001","first_frame":"/data/rollout-0001/first.png","reference_video":"/data/rollout-0001/history.mp4","instruction":"<Picture 1> is the current robot-camera observation. <Video 1> is the recent trajectory. Predict the next robot-camera video after the commanded motion.","target_video":"/data/rollout-0001/future.mp4"}
```

Required fields:

- `first_frame`: RGB image of the current observation.
- `reference_video`: recent visual trajectory or another visual reference. Its audio is ignored by this video-only trainer.
- `instruction`: text command/context. It may refer to the automatically inserted native H3 labels `<Picture 1>` and `<Video 1>`.
- `target_video`: ground-truth future rollout to predict.

The cache step resamples both videos to 24 fps, `--frames` frames, and the requested `--height` × `--width` canvas. The canvas must be a multiple of 32, and the frame count must satisfy `17 * n + 5`; the default 124 frames is about 5.2 seconds at 24 fps. Keep rollout durations and camera geometry consistent across the dataset whenever possible.

### Cache frozen conditions

Caching runs the video VAE and Qwen3-VL conditioner before training. This deliberately keeps those large components out of the DiT training process. Use one visible PPU first; `--text-device-map auto` is the default for the Qwen3-VL conditioner.

```bash
CUDA_VISIBLE_DEVICES=0 python3 train_dit_lora.py --prepare-cache \
  --manifest data/train.jsonl \
  --cache-dir cache/world \
  --model-path /lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635 \
  --height 352 --width 640 --frames 124
```

Existing cache files are retained, so the command can be rerun after an interruption.

### Train the DiT LoRA

```bash
CUDA_VISIBLE_DEVICES=0 python3 train_dit_lora.py --train \
  --cache-dir cache/world \
  --output-dir runs/world-lora \
  --model-path /lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635 \
  --rank 16 --alpha 32 --lr 1e-5 --max-steps 1000 \
  --gradient-accumulation-steps 4
```

`--gradient-accumulation-steps` defaults to `1`. `--max-steps` remains the number of optimizer updates, so each update processes that many micro-batches. With DDP, the effective global batch size is `world_size * gradient_accumulation_steps`, because each micro-batch has size one per rank.

The training process loads only `transformer_ref`, enables gradient checkpointing when the installed model supports it, and saves:

- `adapter-XXXXXX.safetensors`: LoRA weights only.
- `checkpoint-XXXXXX.pt`: LoRA weights plus optimizer state for `--resume`.
- `adapter_config.json`: rank, alpha, dropout, and target modules.

Use `--dry-run` with `--train` to validate cached shapes and LoRA target matching before taking an optimizer step.

### Generate with a trained LoRA

The inference CLI can load either `adapter-XXXXXX.safetensors` or `checkpoint-XXXXXX.pt` produced by this trainer. The matching `adapter_config.json` is found automatically when it is next to the checkpoint; use `--lora-config` to provide it from another directory. These LoRAs are trained only for the `Ref2VA` `transformer_ref` partition, so combine them with `--task ref2va` and image/video references.

```bash
CUDA_VISIBLE_DEVICES=0 python3 minimax_h3_infer.py \
  --task ref2va --lora-path runs/world-lora/adapter-001000.safetensors \
  --frames 124 --height 352 --width 640 \
  --prompt-file prompt.txt \
  --reference image:/data/current.png \
  --reference video:/data/history.mp4 \
  --output output/world_rollout.mp4
```

`--finetune-checkpoint` is an alias for `--lora-path`; it accepts a resumable `checkpoint-XXXXXX.pt` directly.

### Scope and limitations

- This path is **video-only**: it preserves native audio rows in the H3 sequence but does not apply audio loss because the manifest does not contain paired target audio. The adapter is for visual world-model rollouts, not audio generation.
- The first frame is supplied as a Ref2VA image reference, rather than an FL2VA keyframe, because the requested conditioning combines an image and a reference video in one native Ref2VA sequence.
- The script intentionally resizes references to the target rollout canvas to provide fixed robot-world context geometry. This differs from generic H3 image-reference inference, which can use a larger image-reference canvas.
- The inference CLI loads these adapters only for `--task ref2va`, because the trainer fine-tunes the Ref2VA `transformer_ref` partition rather than the T2VA/FL2VA transformer.
