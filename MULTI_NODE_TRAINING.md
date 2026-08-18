# Multi-node LoRA training

Both scripts follow the `HY-WorldPlay/train.sh` LPAI contract. The runtime sets
`NODE_NUM`, `RANK`, `GPU_NUM`, `MASTER_ADDR`, and `MASTER_PORT` on every node.

## 1. Prepare the frozen cache in parallel

Use `prepare_cache_multinode.sh` as the LPAI job command. It starts one worker
per PPU and assigns each manifest row to exactly one global `torchrun` rank.
All nodes must access the same manifest, media files, model directory, and
`CACHE_DIR`. `TEXT_DEVICE_MAP` defaults to `none` so each worker remains on its
rank-local PPU.

```bash
export MANIFEST=/lpai/volumes/base-eb-ali-wl/dulingyi/fang/minimax-H3-PPU/data/train.jsonl
export CACHE_DIR=/lpai/volumes/base-eb-ali-wl/dulingyi/fang/world-cache
export MODEL_PATH=/lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635
export HEIGHT=352 WIDTH=640 FRAMES=124
bash prepare_cache_multinode.sh
```

Pass `--dry-run` to validate the distributed cache launch without encoding data.
Do not change the manifest, `HEIGHT`, `WIDTH`, or `FRAMES` after creating a cache.

## 2. Train the LoRA in parallel

```bash
export CACHE_DIR=/lpai/volumes/base-eb-ali-wl/dulingyi/fang/world-cache
export OUTPUT_DIR=/lpai/volumes/base-eb-ali-wl/dulingyi/fang/minimax-H3-PPU/runs/world-lora-ddp
bash train_dit_lora_multinode.sh \
  --rank 16 --alpha 32 --lr 1e-5 --max-steps 1000 \
  --gradient-accumulation-steps 4 --save-every 100
```

`GPU_NUM` must equal the PPUs visible on each node. Training checkpoints are
written by global rank 0 only. Use `--resume PATH` to continue a training run.

## Run both stages with one command

`run_lora_multinode.sh` first runs the distributed cache stage and starts
training only after every cache worker exits successfully. Its command-line
arguments are forwarded to the training stage only.

```bash
export MANIFEST=/lpai/volumes/base-eb-ali-wl/dulingyi/fang/minimax-H3-PPU/data/train.jsonl
export CACHE_DIR=/lpai/volumes/base-eb-ali-wl/dulingyi/fang/world-cache
export OUTPUT_DIR=/lpai/volumes/base-eb-ali-wl/dulingyi/fang/minimax-H3-PPU/runs/world-lora-ddp
export MODEL_PATH=/lpai/models/MiniMaxAI__MiniMax-H3/26-08-03-0635
export HEIGHT=352 WIDTH=640 FRAMES=124
bash run_lora_multinode.sh --rank 16 --alpha 32 --lr 1e-5 --max-steps 1000
```

Set `SKIP_CACHE=1` only when the shared cache is already complete and matches
the same manifest and geometry.
