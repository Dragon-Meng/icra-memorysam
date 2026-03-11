from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

import offline_build_memory as offline
import online_infer as online


DEFAULT_COMPLEX_INSTRUCTION = (
    "Pick up the Sprite, then hand me the bottle carefully."
)


def _load_mask_bool(mask_path: Path) -> np.ndarray:
    """
    中文：读取 mask 文件并转为 bool 数组。
    English: Load a mask file and convert it to a boolean array.

    Args:
        mask_path: 中文：mask 路径。English: Path to mask image.

    Returns:
        中文：二维 bool mask。English: 2D boolean mask.
    """
    return np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 0


def _save_mask_bool(mask_bool: np.ndarray, out_path: Path) -> None:
    """
    中文：将 bool mask 保存为 PNG。
    English: Save boolean mask as PNG file.

    Args:
        mask_bool: 中文：bool mask。English: Boolean mask.
        out_path: 中文：输出路径。English: Output path.

    Returns:
        中文：无。English: None.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L").save(out_path)


def _derive_cap_mask_from_sprite(sprite_mask: np.ndarray) -> np.ndarray:
    """
    中文：从 sprite bottle 的 mask 派生一个近似 bottle-cap 区域，构造多 NP 样例。
    English: Derive an approximate bottle-cap mask from sprite bottle mask for multi-NP demo.

    Args:
        sprite_mask: 中文：sprite bottle 的 bool mask。English: Sprite bottle boolean mask.

    Returns:
        中文：派生出的 cap bool mask。English: Derived cap boolean mask.
    """
    ys, xs = np.where(sprite_mask)
    if len(xs) == 0:
        raise ValueError("sprite mask is empty, cannot derive cap mask")

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())

    cap_h = max(3, int(0.22 * (y2 - y1 + 1)))
    cap_region = np.zeros_like(sprite_mask, dtype=bool)
    cap_region[y1 : y1 + cap_h, x1 : x2 + 1] = True

    # 只保留与原瓶身 mask 重叠区域，避免越界假阳性
    return np.logical_and(cap_region, sprite_mask)


def _resolve_demo_inputs(base_dir: Path) -> Dict[str, Path]:
    """
    中文：解析 demo 依赖的 sprite 图像与 mask 路径。
    English: Resolve sprite image and mask paths used by the demo.

    Args:
        base_dir: 中文：项目根目录。English: Project root directory.

    Returns:
        中文：包含 image/mask 路径的字典。English: Dict with image/mask paths.
    """
    image_path = base_dir / "sprite_mask_overlay.png"
    bottle_mask_path = base_dir / "sprite_mask.png"
    if not image_path.exists():
        raise FileNotFoundError(f"demo image not found: {image_path}")
    if not bottle_mask_path.exists():
        raise FileNotFoundError(f"demo mask not found: {bottle_mask_path}")
    return {"image": image_path, "bottle_mask": bottle_mask_path}


def _to_posix_rel(path: Path, start: Path) -> str:
    """
    中文：将路径转换为相对 `start` 的 POSIX 字符串，便于云端迁移复现。
    English: Convert path to a POSIX string relative to `start` for cloud portability.

    Args:
        path: 中文：目标路径。English: Target path.
        start: 中文：相对路径基准目录。English: Base directory for relativeness.

    Returns:
        中文：相对 POSIX 路径字符串。English: Relative POSIX path string.
    """
    rel = os.path.relpath(path, start=start)  # 使用相对路径写入中间文件，避免本机绝对路径污染
    return Path(rel).as_posix()


def _resolve_from_base(base_dir: Path, raw_path: str) -> str:
    """
    中文：将 JSON 中的相对路径解析为当前运行可用路径（保持兼容绝对路径输入）。
    English: Resolve JSON path to runtime path (while keeping absolute-path compatibility).

    Args:
        base_dir: 中文：项目根目录。English: Project root directory.
        raw_path: 中文：JSON 中存储的路径字符串。English: Path string from JSON.

    Returns:
        中文：可直接用于读取文件的路径字符串。English: Path string ready for file reading.
    """
    p = Path(raw_path)
    if p.is_absolute():
        return p.as_posix()
    return (base_dir / p).as_posix()


def _generate_mock_mllm_result(base_dir: Path, output_dir: Path) -> Path:
    """
    中文：模拟生成 mllm_result.json（复杂指令 + 多 NP + mask + 候选 prompts）。
    English: Generate mock mllm_result.json with complex instruction, multi-NP masks and candidate prompts.

    Args:
        base_dir: 中文：项目根目录。English: Project root directory.
        output_dir: 中文：输出目录。English: Output directory.

    Returns:
        中文：mllm_result.json 路径。English: Path to generated mllm_result.json.
    """
    paths = _resolve_demo_inputs(base_dir)
    image_path = paths["image"]
    bottle_mask_path = paths["bottle_mask"]

    sample_dir = output_dir / "sample_data"
    sample_dir.mkdir(parents=True, exist_ok=True)

    sprite_mask = _load_mask_bool(bottle_mask_path)
    cap_mask = _derive_cap_mask_from_sprite(sprite_mask)
    cap_mask_path = sample_dir / "sprite_bottle_cap_mask.png"
    _save_mask_bool(cap_mask, cap_mask_path)

    image_rel = _to_posix_rel(image_path, start=base_dir)
    bottle_mask_rel = _to_posix_rel(bottle_mask_path, start=base_dir)
    cap_mask_rel = _to_posix_rel(cap_mask_path, start=base_dir)

    payload: Dict[str, Any] = {
        "instruction": DEFAULT_COMPLEX_INSTRUCTION,
        "image_path": image_rel,
        "np_entries": [
            {
                "np_key": "sprite bottle",
                "mask_path": bottle_mask_rel,
                "candidate_prompts": [
                    "sprite bottle",
                    "green sprite bottle",
                    "soft drink bottle",
                    "plastic soda bottle",
                ],
            },
            {
                "np_key": "bottle cap",
                "mask_path": cap_mask_rel,
                "candidate_prompts": [
                    "bottle cap",
                    "sprite bottle cap",
                    "green bottle cap",
                    "plastic cap",
                ],
            },
        ],
    }

    out_json = output_dir / "mllm_result.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_json


def _query_nps_from_instruction(instruction: str, available_nps: List[str]) -> List[str]:
    """
    中文：根据复杂指令检索应参与在线推理的 NP 列表。
    English: Query NP keys to infer from the complex instruction.

    Args:
        instruction: 中文：复杂指令文本。English: Complex instruction text.
        available_nps: 中文：memory 中可用 NP。English: NP keys available in memory.

    Returns:
        中文：命中的 NP 列表。English: Matched NP list.
    """
    text = instruction.lower()
    matched: List[str] = []
    for np_key in available_nps:
        key = np_key.lower()
        # 先做整短语匹配，再做 token 交并比匹配
        if key in text:
            matched.append(np_key)
            continue
        key_tokens = set(key.split())
        text_tokens = set(text.split())
        overlap = len(key_tokens.intersection(text_tokens))
        if overlap >= max(1, len(key_tokens) // 2):
            matched.append(np_key)

    if len(matched) == 0:
        # 如果复杂指令无法命中，回退为全部 NP，保证 demo 稳定可运行
        return available_nps
    return matched


def main() -> None:
    """
    中文：一键运行 demo：生成 mock MLLM 样例、离线构建 memory、在线多 NP 推理并输出耗时。
    English: One-click demo: generate mock MLLM input, build memory offline, run multi-NP online inference.

    Returns:
        中文：无。English: None.
    """
    parser = argparse.ArgumentParser(description="Multi-NP Scene Memory minimal demo")
    parser.add_argument("--base_dir", type=str, default=".", help="project root directory")
    parser.add_argument("--output_dir", type=str, default="outputs", help="output directory")
    parser.add_argument("--checkpoint_path", type=str, default="assets/sam3.pt")
    parser.add_argument("--bpe_path", type=str, default="assets/bpe_simple_vocab_16e6.txt.gz")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--compile_model", action="store_true")
    args = parser.parse_args()

    base_dir = Path(args.base_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    mllm_json = _generate_mock_mllm_result(base_dir=base_dir, output_dir=output_dir)
    print(f"[DEMO] mock mllm result generated: {mllm_json}")

    payload = json.loads(mllm_json.read_text(encoding="utf-8"))
    instruction = payload["instruction"]
    image_path = _resolve_from_base(base_dir=base_dir, raw_path=payload["image_path"])
    np_entries = payload["np_entries"]

    offline.configure_runtime(
        checkpoint_path=args.checkpoint_path,
        bpe_path=args.bpe_path,
        device=args.device,
        compile_model=args.compile_model,
        output_dir=str(output_dir),
    )
    online.configure_runtime(
        checkpoint_path=args.checkpoint_path,
        bpe_path=args.bpe_path,
        device=args.device,
        compile_model=args.compile_model,
        output_dir=str(output_dir),
    )

    bank: Dict[str, Any] = {"np_entries": {}}
    all_prompt_scores: List[Dict[str, Any]] = []

    for np_item in np_entries:
        np_key = np_item["np_key"]
        mask_path = _resolve_from_base(base_dir=base_dir, raw_path=np_item["mask_path"])
        candidate_prompts = np_item.get("candidate_prompts", [])

        entry = offline.build_memory_bank_for_object(
            object_id=np_key,
            image_paths=[image_path],
            mask_paths=[mask_path],
            candidate_prompts=candidate_prompts,
        )
        bank["np_entries"][np_key] = entry
        all_prompt_scores.append(
            {
                "np_key": np_key,
                "scores": entry["stable_text_embedding"]["prompt_scores"],
                "selected": entry["stable_text_embedding"]["selected_prompts"],
            }
        )

    offline.dump_offline_prompt_scores(
        score_rows=all_prompt_scores,
        path=str((output_dir / "offline_prompt_scores.json").as_posix()),
    )

    target_nps = _query_nps_from_instruction(
        instruction=instruction,
        available_nps=sorted(list(bank["np_entries"].keys())),
    )
    query_bank = {"np_entries": {k: bank["np_entries"][k] for k in target_nps}}

    online_res = online.run_memory_conditioned_inference(
        image_path=image_path,
        memory_entry=query_bank,
    )

    print("[DEMO] instruction:", instruction)
    print("[DEMO] matched NPs:", target_nps)
    print("[DEMO] result mask paths:")
    for np_key, p in online_res["result_mask_paths"].items():
        print(f"  - {np_key}: {p}")
    print(f"[DEMO] overlay: {online_res['overlay_path']}")
    print(f"[DEMO] timing json: {online_res['timing_path']}")


if __name__ == "__main__":
    main()
