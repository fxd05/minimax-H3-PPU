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

For a long Context-IR prompt, save it as UTF-8 text and pass its file path instead:

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 minimax_h3_infer.py \
  --task t2va --duration 5 --height 544 --width 960 \
  --prompt-file prompts/fox.txt
```

For keyframes, use `--task fl2va --image first.png --last-image last.png`. For multimodal references, use `--task ref2va` with ordered `--reference image:PATH`, `--reference video:PATH`, and/or `--reference audio:PATH` options. Output is an MP4 under `output/` unless `--output` is given.

`--duration` accepts 5–15 seconds and aligns the frame count to H3's `17 * n + 5` VAE constraint. With the current H3 blocks, requests above `14.375` seconds round beyond the supported 345-frame limit and are rejected before weights load. CPU auto-offload is enabled by default with a 12GB device-memory reserve. Set `CUDA_VISIBLE_DEVICES` to PPUs you own, then use `--device cuda:0` (or another visible index) if needed.
