#!/usr/bin/env bash
set -euo pipefail

# 中文：使用相对路径默认值，便于直接上传到云端复现。
BASE_DIR="${BASE_DIR:-.}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-assets/sam3.pt}"
BPE_PATH="${BPE_PATH:-assets/bpe_simple_vocab_16e6.txt.gz}"
DEVICE="${DEVICE:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MLLM_JSON="${MLLM_JSON:-}"

mkdir -p "${OUTPUT_DIR}"

echo "[Stage 1/2] Offline memory build started..."
BASE_DIR="${BASE_DIR}" \
OUTPUT_DIR="${OUTPUT_DIR}" \
CHECKPOINT_PATH="${CHECKPOINT_PATH}" \
BPE_PATH="${BPE_PATH}" \
DEVICE="${DEVICE}" \
MLLM_JSON="${MLLM_JSON}" \
"${PYTHON_BIN}" - <<'PY'
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List

import offline_build_memory as offline
from run_sprite_demo import _generate_mock_mllm_result, _resolve_from_base


def _must_file(path: Path, name: str) -> None:
    """
    中文：检查关键文件是否存在，不存在则立即报错终止。
    English: Validate required file existence and fail fast if missing.

    Args:
        path: 中文：文件路径。English: File path.
        name: 中文：检查项名称。English: Check item name.

    Returns:
        中文：无。English: None.
    """
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")


base_dir = Path(os.environ["BASE_DIR"]).expanduser()
output_dir = Path(os.environ["OUTPUT_DIR"]).expanduser()
ckpt = os.environ["CHECKPOINT_PATH"]
bpe = os.environ["BPE_PATH"]
device = os.environ.get("DEVICE") or None
mllm_json_env = (os.environ.get("MLLM_JSON") or "").strip()

_must_file(Path(ckpt), "checkpoint")
_must_file(Path(bpe), "bpe")

# 中文：优先使用用户提供的 mllm_result.json；否则自动生成 mock 样例。
if mllm_json_env:
    mllm_json_path = Path(mllm_json_env)
    if not mllm_json_path.is_absolute():
        mllm_json_path = base_dir / mllm_json_path
    _must_file(mllm_json_path, "mllm_result.json")
else:
    mllm_json_path = _generate_mock_mllm_result(base_dir=base_dir, output_dir=output_dir)

payload = json.loads(mllm_json_path.read_text(encoding="utf-8"))
instruction = payload["instruction"]
image_path = _resolve_from_base(base_dir=base_dir, raw_path=payload["image_path"])
np_items: List[Dict[str, Any]] = payload["np_entries"]

print("[Offline] instruction:", instruction)
print("[Offline] image:", payload["image_path"])
for item in np_items:
    print(f"[Offline] np={item['np_key']} mask={item['mask_path']}")

offline.configure_runtime(
    checkpoint_path=ckpt,
    bpe_path=bpe,
    device=device,
    compile_model=False,
    output_dir=str(output_dir),
)

bank: Dict[str, Any] = {"np_entries": {}}
score_rows: List[Dict[str, Any]] = []
skip_np: List[str] = []

for item in np_items:
    np_key = str(item["np_key"])
    mask_path = _resolve_from_base(base_dir=base_dir, raw_path=str(item["mask_path"]))
    candidate_prompts = item.get("candidate_prompts", [])

    if not Path(mask_path).exists():
        print(f"[Offline][Skip] mask not found for np='{np_key}': {mask_path}")
        skip_np.append(np_key)
        continue

    entry = offline.build_memory_bank_for_object(
        object_id=np_key,
        image_paths=[image_path],
        mask_paths=[mask_path],
        candidate_prompts=candidate_prompts,
    )
    bank["np_entries"][np_key] = entry
    score_rows.append(
        {
            "np_key": np_key,
            "scores": entry["stable_text_embedding"]["prompt_scores"],
            "selected": entry["stable_text_embedding"]["selected_prompts"],
        }
    )

if len(bank["np_entries"]) == 0:
    raise RuntimeError("no valid NP entry built in offline stage")

offline.dump_offline_prompt_scores(
    score_rows=score_rows,
    path=str((output_dir / "offline_prompt_scores.json").as_posix()),
)

cache = {
    "instruction": instruction,
    "image_path": image_path,
    "bank": bank,
    "skip_np": skip_np,
}
cache_path = output_dir / "scene_memory_cache.pkl"
with open(cache_path, "wb") as f:
    pickle.dump(cache, f)

print("[Offline] cache:", cache_path.as_posix())
print("[Offline] prompt scores:", (output_dir / "offline_prompt_scores.json").as_posix())
print("[Offline] prompt masks dir:", (output_dir / "offline" / "pred_masks").as_posix())
PY

echo "[Stage 2/2] Online inference started..."
BASE_DIR="${BASE_DIR}" \
OUTPUT_DIR="${OUTPUT_DIR}" \
CHECKPOINT_PATH="${CHECKPOINT_PATH}" \
BPE_PATH="${BPE_PATH}" \
DEVICE="${DEVICE}" \
"${PYTHON_BIN}" - <<'PY'
import os
import pickle
from pathlib import Path

import online_infer as online
from run_sprite_demo import _query_nps_from_instruction

base_dir = Path(os.environ["BASE_DIR"]).expanduser()
output_dir = Path(os.environ["OUTPUT_DIR"]).expanduser()
ckpt = os.environ["CHECKPOINT_PATH"]
bpe = os.environ["BPE_PATH"]
device = os.environ.get("DEVICE") or None

cache_path = output_dir / "scene_memory_cache.pkl"
if not cache_path.exists():
    raise FileNotFoundError(f"offline cache not found: {cache_path}")

with open(cache_path, "rb") as f:
    cache = pickle.load(f)

instruction = cache["instruction"]
image_path = cache["image_path"]
bank = cache["bank"]

available_nps = sorted(list(bank["np_entries"].keys()))
target_nps = _query_nps_from_instruction(instruction, available_nps)
query_bank = {"np_entries": {k: bank["np_entries"][k] for k in target_nps}}

online.configure_runtime(
    checkpoint_path=ckpt,
    bpe_path=bpe,
    device=device,
    compile_model=False,
    output_dir=str(output_dir),
)

res = online.run_memory_conditioned_inference(
    image_path=image_path,
    memory_entry=query_bank,
)

print("[Online] image:", Path(image_path).as_posix())
print("[Online] matched_nps:", target_nps)
for np_key, mask_path in res["result_mask_paths"].items():
    print(f"[Online] mask {np_key}: {mask_path}")
print("[Online] overlay:", res["overlay_path"])
print("[Online] timing:", res["timing_path"])
PY

echo "[Done] Offline cache + online inference finished."
