import json
import random
from pathlib import Path

ROOT = Path(r"/lpai/volumes/base-eb-ali-wl/dulingyi/dataset_track1")
DATA_DIR = ROOT / "data" / "fixed_scene_task"
FRAME_DIR = ROOT / "first_frame" / "fixed_scene_task"
INSTR_DIR = ROOT / "instructions" / "fixed_scene_task"

random.seed(20260806)
ids = sorted(random.sample(range(1, 1001), 20))

items = []
for i in ids:
    instr_path = INSTR_DIR / f"episode{i}.json"
    with open(instr_path, "r", encoding="utf-8") as f:
        instruction = json.load(f)["instruction"]

    items.append({
        "episode_id": i,
        "name": f"episode{i}",
        "instruction": instruction,
        "hdf5_path": str((DATA_DIR / f"episode{i}.hdf5").resolve()).replace("\\", "/"),
        "first_frame_path": str((FRAME_DIR / f"episode{i}.png").resolve()).replace("\\", "/"),
        "instruction_path": str(instr_path.resolve()).replace("\\", "/"),
    })

manifest = {
    "dataset": "fixed_scene_task",
    "root": str(ROOT.resolve()).replace("\\", "/"),
    "total_pool": 1000,
    "sample_size": len(items),
    "sampling": {"method": "random.sample", "seed": 20260806},
    "items": items,
}

out = ROOT / "sample_manifest.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print(f"Wrote {out}")
print(f"Sampled ids: {ids}")

