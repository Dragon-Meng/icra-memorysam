from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw
import torch

import memory_bank
import offline_build_memory as offline
import online_infer as online


APP_TITLE = "Prompt Token Memory Workbench for SAM3"
APP_SUBTITLE = "Offline Scene Memory Construction and Online Promptless Inference"
DEFAULT_CHECKPOINT_PATH = "assets/sam3.pt"
DEFAULT_BPE_PATH = "assets/bpe_simple_vocab_16e6.txt.gz"
DEFAULT_OUTPUT_DIR = "outputs"
DEFAULT_MEMORY_BANK_PATH = "outputs/scene_memory_bank.pt"


APP_CSS = """
.workbench-wrap {
  max-width: 1280px;
  margin: 0 auto;
}
.panel-card {
  border: 1px solid #dbe2ea;
  border-radius: 14px;
  padding: 14px;
  background: #ffffff;
}
.section-title {
  font-weight: 600;
  font-size: 1.02rem;
}
"""


def _as_path_list(files: Any) -> List[str]:
    """
    中文：将 Gradio 文件输入统一转换为路径列表。
    English: Normalize Gradio file inputs into a list of file paths.

    Args:
        files: 中文：Gradio 返回的文件对象/路径/列表。English: Gradio file object(s) or path(s).

    Returns:
        中文：可直接读取的文件路径列表。English: List of readable file paths.
    """
    if files is None:
        return []

    raw_items = files if isinstance(files, list) else [files]
    path_list: List[str] = []
    for item in raw_items:
        if item is None:
            continue
        if isinstance(item, str):
            path_list.append(item)
            continue
        if hasattr(item, "name"):
            path_list.append(str(item.name))
            continue
        if isinstance(item, dict) and "name" in item:
            path_list.append(str(item["name"]))
            continue
        raise TypeError(f"unsupported file input type: {type(item)}")

    return path_list


def _sanitize_name(name: str) -> str:
    """
    中文：将任意文本清洗为文件名安全片段。
    English: Sanitize free-form text into a filename-safe token.

    Args:
        name: 中文：原始文本。English: Raw text.

    Returns:
        中文：可用于文件名的安全字符串。English: Filename-safe token.
    """
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "target"


def _ensure_output_dir(output_dir: str) -> Path:
    """
    中文：确保输出目录存在并返回 Path 对象。
    English: Ensure output directory exists and return its Path object.

    Args:
        output_dir: 中文：输出目录字符串。English: Output directory string.

    Returns:
        中文：输出目录路径对象。English: Output directory path object.
    """
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _guess_task_type(instruction: str) -> str:
    """
    中文：根据指令中的动作词粗略推断任务类型。
    English: Infer a coarse task type from action words in the instruction.

    Args:
        instruction: 中文：用户输入的复杂任务指令。English: User-provided complex instruction.

    Returns:
        中文：任务类型字符串。English: Task type string.
    """
    text = instruction.lower().strip()
    if any(x in text for x in ["open", "unlock", "unscrew"]):
        return "open"
    if any(x in text for x in ["pick", "grab", "take"]):
        return "pick"
    if any(x in text for x in ["give", "hand", "deliver"]):
        return "handover"
    return "generic_manipulation"


def _infer_target_nps(instruction: str) -> Tuple[str, Optional[str]]:
    """
    中文：从文本启发式抽取目标 object 与 part 概念。
    English: Heuristically extract target object and part concepts from instruction text.

    Args:
        instruction: 中文：复杂任务指令。English: Complex task instruction.

    Returns:
        中文：`(target_object, target_part_or_none)`。English: `(target_object, target_part_or_none)`.
    """
    text = instruction.lower()

    target_object = "target object"
    if "sprite" in text and "bottle" in text:
        target_object = "sprite bottle"
    elif "bottle" in text:
        target_object = "bottle"
    elif "cup" in text:
        target_object = "cup"

    target_part: Optional[str] = None
    if any(x in text for x in ["cap", "lid", "top"]):
        if "bottle" in target_object:
            target_part = "bottle cap"
        else:
            target_part = f"{target_object} part"

    return target_object, target_part


def _create_mock_annotation(
    image_path: str,
    label: str,
    index: int,
    output_dir: str,
) -> Dict[str, Any]:
    """
    中文：为 mock MLLM backend 生成统一 annotation schema（含 bbox 与 mask）。
    English: Create a mock MLLM annotation in the unified schema with bbox and mask.

    Args:
        image_path: 中文：场景图路径。English: Scene image path.
        label: 中文：语义标签。English: Semantic label.
        index: 中文：第几个目标，用于错开位置。English: Target index for positional offset.
        output_dir: 中文：输出目录。English: Output directory.

    Returns:
        中文：统一 annotation 字典。English: Unified annotation dictionary.
    """
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    # 中文：用固定比例矩形生成稳定可复现的 mock 监督区域
    box_w = max(16, int(width * (0.30 - min(index, 2) * 0.04)))
    box_h = max(16, int(height * (0.40 - min(index, 2) * 0.06)))
    cx = int(width * (0.45 + 0.12 * min(index, 2)))
    cy = int(height * (0.55 - 0.08 * min(index, 2)))

    x1 = max(0, cx - box_w // 2)
    y1 = max(0, cy - box_h // 2)
    x2 = min(width - 1, x1 + box_w)
    y2 = min(height - 1, y1 + box_h)

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y1 : y2 + 1, x1 : x2 + 1] = 255

    mask_dir = _ensure_output_dir(output_dir) / "ui_mock_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    mask_path = mask_dir / f"{_sanitize_name(label)}_{index:02d}.png"
    Image.fromarray(mask, mode="L").save(mask_path)

    return {
        "label": label,
        "bbox": [int(x1), int(y1), int(x2), int(y2)],
        "mask": {"path": str(mask_path.as_posix()), "shape": [int(height), int(width)]},
        "score": 1.0,
        "source": "mock_gemini",
    }


def _run_mock_task_parsing(
    instruction: str,
    scene_image_path: str,
    output_dir: str,
) -> Dict[str, Any]:
    """
    中文：执行 mock task parsing，输出与未来 Gemini backend 对齐的结构。
    English: Run mock task parsing and return a structure compatible with future Gemini backend.

    Args:
        instruction: 中文：复杂任务指令。English: Complex task instruction.
        scene_image_path: 中文：场景图路径。English: Scene image path.
        output_dir: 中文：输出目录。English: Output directory.

    Returns:
        中文：结构化解析结果。English: Structured parsing result.
    """
    instruction = instruction.strip()
    if not instruction:
        raise ValueError("instruction is empty")

    task_type = _guess_task_type(instruction)
    target_object, target_part = _infer_target_nps(instruction)

    labels: List[str] = [target_object]
    if target_part and target_part not in labels:
        labels.append(target_part)

    candidate_prompts_by_np: Dict[str, List[str]] = {}
    annotations: Dict[str, Dict[str, Any]] = {}
    for idx, label in enumerate(labels):
        candidate_prompts_by_np[label] = offline.generate_candidate_prompts(label)
        annotations[label] = _create_mock_annotation(
            image_path=scene_image_path,
            label=label,
            index=idx,
            output_dir=output_dir,
        )

    return {
        "backend": "mock_gemini",
        "instruction": instruction,
        "task_type": task_type,
        "target_object": target_object,
        "target_part": target_part,
        "semantic_labels": labels,
        "candidate_prompts_by_np": candidate_prompts_by_np,
        "annotations": annotations,
        "scene_image_path": scene_image_path,
    }


def _load_mask_bool(mask_path: str) -> np.ndarray:
    """
    中文：读取 mask 并转换为 bool 数组。
    English: Load mask from disk and convert it to a boolean array.

    Args:
        mask_path: 中文：mask 文件路径。English: Mask file path.

    Returns:
        中文：二维 bool mask。English: 2D boolean mask.
    """
    return np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) > 0


def _bbox_from_mask(mask_bool: np.ndarray) -> List[int]:
    """
    中文：从二值 mask 计算紧致边界框。
    English: Compute a tight bounding box from a binary mask.

    Args:
        mask_bool: 中文：二维 bool mask。English: 2D boolean mask.

    Returns:
        中文：`[x1, y1, x2, y2]`。English: `[x1, y1, x2, y2]`.
    """
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        raise ValueError("mask is empty")
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _overlay_mask(
    image_np: np.ndarray,
    mask_bool: np.ndarray,
    color_rgb: Tuple[int, int, int],
    alpha: float,
) -> np.ndarray:
    """
    中文：将单个二值 mask 以半透明方式叠加到图像。
    English: Alpha-blend one binary mask onto an image.

    Args:
        image_np: 中文：原始 RGB 图像数组。English: Original RGB image array.
        mask_bool: 中文：bool mask。English: Boolean mask.
        color_rgb: 中文：叠加颜色。English: Overlay color.
        alpha: 中文：混合系数。English: Blend ratio.

    Returns:
        中文：叠加后的图像数组。English: Image array after overlay.
    """
    out = image_np.copy()
    color = np.asarray(color_rgb, dtype=np.float32).reshape(1, 1, 3)
    mask3 = mask_bool.astype(np.float32)[..., None]
    out_f = out.astype(np.float32)
    out_f = out_f * (1.0 - alpha * mask3) + color * (alpha * mask3)
    return np.clip(out_f, 0, 255).astype(np.uint8)


def _render_annotation_preview(
    image_path: str,
    annotations: Dict[str, Dict[str, Any]],
) -> np.ndarray:
    """
    中文：将多个 annotation 的 mask 与 bbox 绘制到同一张预览图。
    English: Render masks and bounding boxes from multiple annotations on one preview image.

    Args:
        image_path: 中文：场景图路径。English: Scene image path.
        annotations: 中文：按 label 索引的 annotation 字典。English: Annotation dict keyed by label.

    Returns:
        中文：RGB 预览图数组。English: RGB preview image array.
    """
    image_np = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    colors = [(255, 96, 96), (76, 184, 255), (88, 220, 128), (255, 196, 96)]

    draw_img = image_np
    for idx, (label, ann) in enumerate(annotations.items()):
        mask_path = ann["mask"]["path"]
        mask = _load_mask_bool(mask_path)
        color = colors[idx % len(colors)]
        draw_img = _overlay_mask(draw_img, mask, color_rgb=color, alpha=0.38)

    canvas = Image.fromarray(draw_img)
    painter = ImageDraw.Draw(canvas)
    for idx, (label, ann) in enumerate(annotations.items()):
        color = colors[idx % len(colors)]
        x1, y1, x2, y2 = ann["bbox"]
        painter.rectangle([x1, y1, x2, y2], outline=color, width=3)
        painter.text((x1 + 3, max(0, y1 - 16)), str(label), fill=color)

    return np.asarray(canvas, dtype=np.uint8)


def _build_parse_display(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    中文：将解析结果整理为前端展示友好的 JSON。
    English: Convert parse result into a display-friendly JSON payload.

    Args:
        result: 中文：内部 task parsing 结果。English: Internal task parsing result.

    Returns:
        中文：用于 JSON 组件的展示字典。English: Display dictionary for JSON component.
    """
    annotation_display = {}
    for key, ann in result.get("annotations", {}).items():
        annotation_display[key] = {
            "label": ann["label"],
            "bbox": ann["bbox"],
            "mask": ann["mask"],
            "score": ann["score"],
            "source": ann["source"],
        }

    return {
        "backend": result.get("backend", "unknown"),
        "instruction": result.get("instruction", ""),
        "task_type": result.get("task_type", ""),
        "target_object": result.get("target_object", ""),
        "target_part": result.get("target_part", ""),
        "semantic_labels": result.get("semantic_labels", []),
        "candidate_prompts_by_np": result.get("candidate_prompts_by_np", {}),
        "annotations": annotation_display,
    }


def _safe_memory_bank_state(state: Any) -> Dict[str, Any]:
    """
    中文：将任意状态对象归一化为合法 memory bank 结构。
    English: Normalize arbitrary state object into a valid memory-bank structure.

    Args:
        state: 中文：Gradio state 中的原始对象。English: Raw object from Gradio state.

    Returns:
        中文：合法 `{"np_entries": {...}}` 结构。English: Valid `{"np_entries": {...}}` structure.
    """
    if isinstance(state, dict) and isinstance(state.get("np_entries"), dict):
        return state
    return {"np_entries": {}}


def _configure_runtime(
    checkpoint_path: str,
    bpe_path: str,
    device: str,
    compile_model: bool,
    output_dir: str,
) -> None:
    """
    中文：统一配置 offline/online 两条运行时，保证同一模型配置。
    English: Configure both offline and online runtimes with consistent model settings.

    Args:
        checkpoint_path: 中文：SAM3 权重路径。English: SAM3 checkpoint path.
        bpe_path: 中文：BPE 路径。English: BPE path.
        device: 中文：运行设备字符串。English: Runtime device string.
        compile_model: 中文：是否编译模型。English: Whether to compile model.
        output_dir: 中文：输出目录。English: Output directory.

    Returns:
        中文：无。English: None.
    """
    device_opt: Optional[str] = device.strip() if device and device.strip() else None
    offline.configure_runtime(
        checkpoint_path=checkpoint_path.strip() if checkpoint_path.strip() else None,
        bpe_path=bpe_path.strip() if bpe_path.strip() else None,
        device=device_opt,
        compile_model=bool(compile_model),
        output_dir=output_dir,
    )
    online.configure_runtime(
        checkpoint_path=checkpoint_path.strip() if checkpoint_path.strip() else None,
        bpe_path=bpe_path.strip() if bpe_path.strip() else None,
        device=device_opt,
        compile_model=bool(compile_model),
        output_dir=output_dir,
    )


def _fallback_candidate_prompts(target_np: str, parse_state: Dict[str, Any]) -> List[str]:
    """
    中文：获取目标 NP 的候选 prompts，优先来自 task parsing，其次本地生成。
    English: Resolve candidate prompts for a target NP from parse state first, then local fallback.

    Args:
        target_np: 中文：目标 NP。English: Target NP.
        parse_state: 中文：task parsing 状态。English: Task parsing state.

    Returns:
        中文：候选 prompt 列表。English: Candidate prompt list.
    """
    parse_prompts = parse_state.get("candidate_prompts_by_np", {}) if isinstance(parse_state, dict) else {}
    prompts = parse_prompts.get(target_np, []) if isinstance(parse_prompts, dict) else []
    if prompts:
        return [str(p) for p in prompts]
    return offline.generate_candidate_prompts(target_np)


def _parse_candidate_prompt_text(text: str, fallback: Sequence[str]) -> List[str]:
    """
    中文：将多行文本解析为候选 prompts，空输入时使用 fallback。
    English: Parse multiline prompt text into candidates; use fallback when input is empty.

    Args:
        text: 中文：用户输入的多行 prompt 文本。English: User-provided multiline prompt text.
        fallback: 中文：默认 prompt 列表。English: Default prompt list.

    Returns:
        中文：去重后的 prompt 列表。English: Deduplicated prompt list.
    """
    rows = [r.strip() for r in text.splitlines()] if text else []
    rows = [r for r in rows if r]
    base = rows if rows else list(fallback)

    dedup: List[str] = []
    seen = set()
    for item in base:
        norm = " ".join(item.lower().split())
        if not norm or norm in seen:
            continue
        seen.add(norm)
        dedup.append(item)
    return dedup


def _annotation_from_manual_mask(target_np: str, mask_path: str) -> Dict[str, Any]:
    """
    中文：从手工上传 mask 构建统一 annotation schema。
    English: Build unified annotation schema from a manually uploaded mask.

    Args:
        target_np: 中文：目标 NP。English: Target NP.
        mask_path: 中文：手工 mask 路径。English: Manual mask path.

    Returns:
        中文：统一 annotation 字典。English: Unified annotation dictionary.
    """
    mask_bool = _load_mask_bool(mask_path)
    bbox = _bbox_from_mask(mask_bool)
    return {
        "label": target_np,
        "bbox": bbox,
        "mask": {"path": mask_path, "shape": [int(mask_bool.shape[0]), int(mask_bool.shape[1])]},
        "score": 1.0,
        "source": "manual_upload",
    }


def _resolve_supervision_annotation(
    supervision_source: str,
    target_np: str,
    parse_state: Dict[str, Any],
    manual_mask_path: Optional[str],
) -> Dict[str, Any]:
    """
    中文：按监督来源选择并返回目标 annotation。
    English: Select and return target annotation according to supervision source.

    Args:
        supervision_source: 中文：监督来源字符串。English: Supervision source string.
        target_np: 中文：目标 NP。English: Target NP.
        parse_state: 中文：task parsing 状态。English: Task parsing state.
        manual_mask_path: 中文：手工上传 mask 路径（可空）。English: Optional manual mask path.

    Returns:
        中文：统一 annotation 字典。English: Unified annotation dictionary.
    """
    annotations = parse_state.get("annotations", {}) if isinstance(parse_state, dict) else {}

    if supervision_source == "gemini mask / bbox":
        if target_np not in annotations:
            raise ValueError(f"gemini/mock annotation not found for target '{target_np}'")
        return annotations[target_np]

    if supervision_source == "manual uploaded mask":
        if not manual_mask_path:
            raise ValueError("manual mask is required when supervision source is manual uploaded mask")
        return _annotation_from_manual_mask(target_np=target_np, mask_path=manual_mask_path)

    if supervision_source == "sam3-generated mask (placeholder)":
        if manual_mask_path:
            ann = _annotation_from_manual_mask(target_np=target_np, mask_path=manual_mask_path)
            ann["source"] = "sam3_generated_placeholder"
            return ann
        if target_np in annotations:
            ann = copy.deepcopy(annotations[target_np])
            ann["source"] = "sam3_generated_placeholder"
            return ann
        raise ValueError("sam3-generated placeholder requires manual mask or gemini/mock annotation")

    raise ValueError(f"unsupported supervision source: {supervision_source}")


def _memory_entry_summary(entry: Dict[str, Any]) -> Dict[str, Any]:
    """
    中文：提取 memory entry 的关键状态与张量形状摘要。
    English: Extract key status and tensor-shape summary from one memory entry.

    Args:
        entry: 中文：单个 NP memory entry。English: One NP memory entry.

    Returns:
        中文：用于界面展示的摘要字典。English: Summary dictionary for UI display.
    """
    stable = entry.get("stable_text_embedding", {})
    exemplar = entry.get("exemplar_embedding", {})
    text_outputs = stable.get("text_outputs", {})

    lf = text_outputs.get("language_features")
    lm = text_outputs.get("language_mask")
    le = text_outputs.get("language_embeds")
    ep = exemplar.get("prompt_embed")
    em = exemplar.get("prompt_mask")

    selected_prompts = stable.get("selected_prompts", [])

    return {
        "np_key": entry.get("np_key", ""),
        "stable_text_embedding_ready": lf is not None and lm is not None and le is not None,
        "exemplar_embedding_ready": ep is not None and em is not None,
        "stable_text_shapes": {
            "language_features": list(lf.shape) if isinstance(lf, torch.Tensor) else None,
            "language_mask": list(lm.shape) if isinstance(lm, torch.Tensor) else None,
            "language_embeds": list(le.shape) if isinstance(le, torch.Tensor) else None,
        },
        "exemplar_shapes": {
            "prompt_embed": list(ep.shape) if isinstance(ep, torch.Tensor) else None,
            "prompt_mask": list(em.shape) if isinstance(em, torch.Tensor) else None,
        },
        "selected_prompts": selected_prompts,
    }


def _memory_bank_summary(bank: Dict[str, Any]) -> Dict[str, Any]:
    """
    中文：生成 scene memory bank 的全局摘要。
    English: Build a global summary for the scene memory bank.

    Args:
        bank: 中文：memory bank 字典。English: Memory-bank dictionary.

    Returns:
        中文：摘要字典。English: Summary dictionary.
    """
    np_entries = bank.get("np_entries", {}) if isinstance(bank, dict) else {}
    summary_entries = {}
    for np_key, entry in np_entries.items():
        entry_summary = _memory_entry_summary(entry)
        summary_entries[np_key] = {
            "stable_text_embedding_ready": entry_summary["stable_text_embedding_ready"],
            "exemplar_embedding_ready": entry_summary["exemplar_embedding_ready"],
            "selected_prompt_count": len(entry_summary["selected_prompts"]),
        }

    return {
        "num_entries": int(len(np_entries)),
        "object_ids": sorted(list(np_entries.keys())),
        "entries": summary_entries,
    }


def _prompt_score_table_rows(entry: Dict[str, Any]) -> List[List[Any]]:
    """
    中文：从 entry 中提取 per-prompt 指标表格行。
    English: Extract per-prompt metric rows from one memory entry.

    Args:
        entry: 中文：单个 NP memory entry。English: One NP memory entry.

    Returns:
        中文：二维表格行数据。English: 2D table rows.
    """
    prompt_scores = entry.get("stable_text_embedding", {}).get("prompt_scores", [])
    rows: List[List[Any]] = []
    for row in prompt_scores:
        rows.append(
            [
                row.get("prompt", ""),
                float(row.get("mean_dice", 0.0)),
                float(row.get("mean_iou", 0.0)),
                float(row.get("mean_score", 0.0)),
            ]
        )
    return rows


def _crop_bbox_region(image_path: str, bbox: Sequence[int]) -> np.ndarray:
    """
    中文：按 bbox 裁剪局部图像并返回 RGB 数组。
    English: Crop local image region by bbox and return RGB array.

    Args:
        image_path: 中文：图像路径。English: Image path.
        bbox: 中文：`[x1, y1, x2, y2]`。English: `[x1, y1, x2, y2]`.

    Returns:
        中文：裁剪后的 RGB 图像数组。English: Cropped RGB image array.
    """
    image = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, min(w - 1, x1))
    x2 = max(0, min(w - 1, x2))
    y1 = max(0, min(h - 1, y1))
    y2 = max(0, min(h - 1, y2))
    if x2 < x1 or y2 < y1:
        raise ValueError("invalid bbox for crop")
    return image[y1 : y2 + 1, x1 : x2 + 1]


def _build_inference_result_card(
    object_id: str,
    result_mask: np.ndarray,
    mask_path: str,
) -> Dict[str, Any]:
    """
    中文：将在线推理结果整理为结构化输出字段。
    English: Convert online inference outputs into structured display fields.

    Args:
        object_id: 中文：目标 object id。English: Target object id.
        result_mask: 中文：预测二值 mask。English: Predicted binary mask.
        mask_path: 中文：预测 mask 文件路径。English: Saved mask file path.

    Returns:
        中文：结果卡片字典。English: Result card dictionary.
    """
    mask_bool = result_mask.astype(bool)
    bbox = _bbox_from_mask(mask_bool) if mask_bool.any() else None
    score = float(mask_bool.mean())

    return {
        "label": object_id,
        "bbox": bbox,
        "score": score,
        "mask": {
            "path": mask_path,
            "shape": [int(result_mask.shape[0]), int(result_mask.shape[1])],
        },
        "source": "online_promptless_inference",
    }


def _make_exemplar_disabled_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    """
    中文：构造“禁用 exemplar memory”版本 entry（保留结构，不改核心在线逻辑）。
    English: Build an entry variant with exemplar memory disabled while preserving pipeline structure.

    Args:
        entry: 中文：原始 memory entry。English: Original memory entry.

    Returns:
        中文：禁用 exemplar 的新 entry。English: New entry with exemplar disabled.
    """
    out = copy.deepcopy(entry)
    exemplar = out.get("exemplar_embedding", {})
    prompt_embed = exemplar.get("prompt_embed")
    prompt_mask = exemplar.get("prompt_mask")

    if not isinstance(prompt_embed, torch.Tensor) or not isinstance(prompt_mask, torch.Tensor):
        raise ValueError("invalid exemplar embedding in memory entry")

    # 中文：使用全零 embedding + 全 True mask，模拟不使用 exemplar 提示
    exemplar["prompt_embed"] = torch.zeros_like(prompt_embed)
    exemplar["prompt_mask"] = torch.ones_like(prompt_mask, dtype=torch.bool)
    return out


def _update_candidate_prompt_box(target_np: str, parse_state: Dict[str, Any]) -> str:
    """
    中文：根据当前 target NP 刷新候选 prompt 文本框。
    English: Refresh candidate prompt textbox according to selected target NP.

    Args:
        target_np: 中文：当前选中的目标 NP。English: Selected target NP.
        parse_state: 中文：task parsing 状态。English: Task parsing state.

    Returns:
        中文：多行 prompt 文本。English: Multiline prompt text.
    """
    if not target_np:
        return ""
    prompts = _fallback_candidate_prompts(target_np=target_np, parse_state=parse_state)
    return "\n".join(prompts)


def _handle_task_parsing(
    instruction: str,
    scene_files: Any,
    output_dir: str,
) -> Tuple[str, Dict[str, Any], Optional[np.ndarray], Dict[str, Any], Any, str]:
    """
    中文：Tab1 事件处理：运行 task parsing 并更新 UI 状态。
    English: Tab-1 handler: run task parsing and update UI states.

    Args:
        instruction: 中文：复杂任务指令。English: Complex task instruction.
        scene_files: 中文：上传场景图列表。English: Uploaded scene image files.
        output_dir: 中文：输出目录。English: Output directory.

    Returns:
        中文：状态文本、解析 JSON、预览图、解析状态、target 下拉更新、候选 prompts 文本。
        English: Status text, parse JSON, preview image, parse state, dropdown update, prompt textbox text.
    """
    try:
        image_paths = _as_path_list(scene_files)
        if len(image_paths) == 0:
            raise ValueError("please upload at least one scene image")

        parse_state = _run_mock_task_parsing(
            instruction=instruction,
            scene_image_path=image_paths[0],
            output_dir=output_dir,
        )
        parse_json = _build_parse_display(parse_state)
        preview = _render_annotation_preview(
            image_path=parse_state["scene_image_path"],
            annotations=parse_state["annotations"],
        )

        targets = list(parse_state.get("semantic_labels", []))
        default_target = targets[0] if targets else None
        prompt_text = _update_candidate_prompt_box(default_target or "", parse_state)

        status = (
            "Task parsing completed. "
            f"task_type={parse_state['task_type']}, targets={targets}, backend=mock_gemini"
        )
        return (
            status,
            parse_json,
            preview,
            parse_state,
            gr.update(choices=targets, value=default_target),
            prompt_text,
        )
    except Exception as exc:
        return (
            f"Task parsing failed: {exc}",
            {"error": str(exc)},
            None,
            {},
            gr.update(choices=[], value=None),
            "",
        )


def _handle_build_memory_bank(
    scene_files: Any,
    target_np: str,
    candidate_prompt_text: str,
    supervision_source: str,
    manual_mask_path: Optional[str],
    parse_state: Dict[str, Any],
    bank_state: Dict[str, Any],
    checkpoint_path: str,
    bpe_path: str,
    device: str,
    compile_model: bool,
    output_dir: str,
) -> Tuple[str, List[List[Any]], Dict[str, Any], Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any], Dict[str, Any], Dict[str, Any], Any]:
    """
    中文：Tab2 事件处理：构建单个 NP 的离线 memory entry，并写入 scene memory bank。
    English: Tab-2 handler: build one NP offline memory entry and write into scene memory bank.

    Args:
        scene_files: 中文：场景图输入。English: Scene image files.
        target_np: 中文：目标 NP。English: Target NP.
        candidate_prompt_text: 中文：候选 prompt 多行文本。English: Multiline candidate prompts.
        supervision_source: 中文：监督来源。English: Supervision source.
        manual_mask_path: 中文：手工 mask 路径。English: Manual mask path.
        parse_state: 中文：task parsing 状态。English: Task parsing state.
        bank_state: 中文：当前 memory bank 状态。English: Current memory-bank state.
        checkpoint_path: 中文：SAM3 权重路径。English: SAM3 checkpoint path.
        bpe_path: 中文：BPE 路径。English: BPE path.
        device: 中文：设备字符串。English: Device string.
        compile_model: 中文：是否编译模型。English: Whether to compile model.
        output_dir: 中文：输出目录。English: Output directory.

    Returns:
        中文：状态文本、prompt分数表、selected prompts、监督预览、exemplar crop、entry摘要、bank摘要、bank状态、在线目标下拉更新。
        English: Status, prompt table, selected prompts, supervision preview, exemplar crop, entry summary, bank summary, bank state, online dropdown update.
    """
    try:
        bank = _safe_memory_bank_state(bank_state)
        image_paths = _as_path_list(scene_files)

        if len(image_paths) == 0:
            fallback_image = parse_state.get("scene_image_path") if isinstance(parse_state, dict) else None
            if fallback_image:
                image_paths = [fallback_image]
        if len(image_paths) == 0:
            raise ValueError("please provide at least one scene image for offline memory construction")

        if not target_np:
            raise ValueError("target object/part is required")

        output_dir = str(_ensure_output_dir(output_dir).as_posix())
        _configure_runtime(
            checkpoint_path=checkpoint_path,
            bpe_path=bpe_path,
            device=device,
            compile_model=compile_model,
            output_dir=output_dir,
        )

        annotation = _resolve_supervision_annotation(
            supervision_source=supervision_source,
            target_np=target_np,
            parse_state=parse_state,
            manual_mask_path=manual_mask_path,
        )
        mask_path = annotation["mask"]["path"]

        fallback_prompts = _fallback_candidate_prompts(target_np=target_np, parse_state=parse_state)
        candidate_prompts = _parse_candidate_prompt_text(
            text=candidate_prompt_text,
            fallback=fallback_prompts,
        )

        entry = offline.build_memory_bank_for_object(
            object_id=target_np,
            image_paths=[image_paths[0]],
            mask_paths=[mask_path],
            candidate_prompts=candidate_prompts,
        )
        bank["np_entries"][target_np] = entry

        # 中文：按现有离线模块格式落盘 prompt score 日志，便于复现实验
        score_rows_for_dump = []
        for np_key, np_entry in bank["np_entries"].items():
            score_rows_for_dump.append(
                {
                    "np_key": np_key,
                    "scores": np_entry["stable_text_embedding"]["prompt_scores"],
                    "selected": np_entry["stable_text_embedding"]["selected_prompts"],
                }
            )
        offline.dump_offline_prompt_scores(
            score_rows=score_rows_for_dump,
            path=str((Path(output_dir) / "offline_prompt_scores.json").as_posix()),
        )

        supervision_preview = _render_annotation_preview(
            image_path=image_paths[0],
            annotations={target_np: annotation},
        )
        exemplar_crop = _crop_bbox_region(image_path=image_paths[0], bbox=annotation["bbox"])

        entry_summary = _memory_entry_summary(entry)
        bank_summary = _memory_bank_summary(bank)
        prompt_table_rows = _prompt_score_table_rows(entry)

        status = (
            "Offline memory construction completed. "
            f"object_id={target_np}, selected_prompt_count={len(entry_summary['selected_prompts'])}, "
            f"supervision_source={annotation['source']}"
        )

        online_choices = sorted(list(bank["np_entries"].keys()))
        return (
            status,
            prompt_table_rows,
            {"selected_prompts": entry_summary["selected_prompts"]},
            supervision_preview,
            exemplar_crop,
            entry_summary,
            bank_summary,
            bank,
            gr.update(choices=online_choices, value=target_np if target_np in online_choices else None),
        )
    except Exception as exc:
        bank = _safe_memory_bank_state(bank_state)
        return (
            f"Offline memory construction failed: {exc}",
            [],
            {"error": str(exc)},
            None,
            None,
            {},
            _memory_bank_summary(bank),
            bank,
            gr.update(),
        )


def _handle_save_memory_bank(
    bank_state: Dict[str, Any],
    save_path: str,
) -> Tuple[str, Dict[str, Any]]:
    """
    中文：将当前 scene memory bank 保存到磁盘。
    English: Save current scene memory bank to disk.

    Args:
        bank_state: 中文：memory bank 状态。English: Memory-bank state.
        save_path: 中文：保存路径。English: Save path.

    Returns:
        中文：状态文本与 bank 摘要。English: Status text and bank summary.
    """
    try:
        bank = _safe_memory_bank_state(bank_state)
        if len(bank["np_entries"]) == 0:
            raise ValueError("memory bank is empty, nothing to save")
        if not save_path.strip():
            raise ValueError("save path is empty")

        memory_bank.save_memory_bank(bank=bank, path=save_path)
        return f"Memory bank saved: {save_path}", _memory_bank_summary(bank)
    except Exception as exc:
        bank = _safe_memory_bank_state(bank_state)
        return f"Save memory bank failed: {exc}", _memory_bank_summary(bank)


def _handle_load_memory_bank(
    load_path: str,
) -> Tuple[str, Dict[str, Any], Dict[str, Any], Any, Any]:
    """
    中文：从磁盘加载 scene memory bank 并更新下拉选项。
    English: Load scene memory bank from disk and refresh dropdown choices.

    Args:
        load_path: 中文：memory bank 文件路径。English: Memory-bank file path.

    Returns:
        中文：状态文本、bank摘要、bank状态、离线目标下拉更新、在线目标下拉更新。
        English: Status, bank summary, bank state, offline dropdown update, online dropdown update.
    """
    try:
        if not load_path.strip():
            raise ValueError("load path is empty")
        bank = memory_bank.load_memory_bank(load_path)
        choices = sorted(list(bank["np_entries"].keys()))
        default_value = choices[0] if choices else None
        summary = _memory_bank_summary(bank)
        return (
            f"Memory bank loaded: {load_path}",
            summary,
            bank,
            gr.update(choices=choices, value=default_value),
            gr.update(choices=choices, value=default_value),
        )
    except Exception as exc:
        empty_bank = {"np_entries": {}}
        return (
            f"Load memory bank failed: {exc}",
            _memory_bank_summary(empty_bank),
            empty_bank,
            gr.update(choices=[], value=None),
            gr.update(choices=[], value=None),
        )


def _compute_mask_centroid(mask_bool: np.ndarray) -> Optional[List[float]]:
    """
    中文：计算二值 mask 质心坐标。
    English: Compute centroid coordinates of a binary mask.

    Args:
        mask_bool: 中文：二值 mask。English: Binary mask.

    Returns:
        中文：`[cx, cy]` 或 `None`。English: `[cx, cy]` or `None`.
    """
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    return [float(xs.mean()), float(ys.mean())]


def _make_local_crop_from_mask(image_path: str, mask_bool: np.ndarray) -> Optional[np.ndarray]:
    """
    中文：根据预测 mask 生成局部 crop 预览。
    English: Generate a local crop preview based on predicted mask.

    Args:
        image_path: 中文：原始图像路径。English: Original image path.
        mask_bool: 中文：预测 mask。English: Predicted mask.

    Returns:
        中文：局部 RGB crop 或 `None`。English: Local RGB crop or `None`.
    """
    if not mask_bool.any():
        return None
    bbox = _bbox_from_mask(mask_bool)
    return _crop_bbox_region(image_path=image_path, bbox=bbox)


def _handle_online_inference(
    current_image_path: Optional[str],
    object_id: str,
    use_exemplar_memory: bool,
    strict_no_online_text_encoder: bool,
    bank_state: Dict[str, Any],
    checkpoint_path: str,
    bpe_path: str,
    device: str,
    compile_model: bool,
    output_dir: str,
) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[np.ndarray], str]:
    """
    中文：Tab3 事件处理：执行在线 promptless inference 并输出结果与耗时。
    English: Tab-3 handler: run online promptless inference and return outputs with latency.

    Args:
        current_image_path: 中文：当前输入图像路径。English: Current input image path.
        object_id: 中文：目标 object id。English: Target object id.
        use_exemplar_memory: 中文：是否启用 exemplar memory。English: Whether to use exemplar memory.
        strict_no_online_text_encoder: 中文：是否严格禁用在线 text encoder。English: Whether strict no-online-text-encoder is requested.
        bank_state: 中文：memory bank 状态。English: Memory-bank state.
        checkpoint_path: 中文：SAM3 权重路径。English: SAM3 checkpoint path.
        bpe_path: 中文：BPE 路径。English: BPE path.
        device: 中文：设备字符串。English: Device string.
        compile_model: 中文：是否编译模型。English: Whether to compile model.
        output_dir: 中文：输出目录。English: Output directory.

    Returns:
        中文：状态文本、mask图、overlay图、结果卡、耗时、skip状态、entry信息、robot局部crop、robot占位文本。
        English: Status, mask image, overlay image, result card, latency, skip flags, entry info, robot local crop, robot placeholder text.
    """
    try:
        bank = _safe_memory_bank_state(bank_state)
        if len(bank["np_entries"]) == 0:
            raise ValueError("memory bank is empty, please build or load memory first")
        if not object_id:
            raise ValueError("please select object id")
        if not current_image_path:
            raise ValueError("please provide current RGB image")

        output_dir = str(_ensure_output_dir(output_dir).as_posix())
        _configure_runtime(
            checkpoint_path=checkpoint_path,
            bpe_path=bpe_path,
            device=device,
            compile_model=compile_model,
            output_dir=output_dir,
        )

        entry = memory_bank.get_memory_entry(bank=bank, object_id=object_id)
        run_entry = _make_exemplar_disabled_entry(entry) if not use_exemplar_memory else entry

        online_result = online.run_memory_conditioned_inference(
            image_path=current_image_path,
            memory_entry={"np_entries": {object_id: run_entry}},
        )

        result_mask = online_result["pred_masks"][object_id]
        mask_uint8 = (result_mask.astype(np.uint8) * 255)
        overlay_image = np.asarray(Image.open(online_result["overlay_path"]).convert("RGB"), dtype=np.uint8)

        result_card = _build_inference_result_card(
            object_id=object_id,
            result_mask=result_mask,
            mask_path=online_result["result_mask_paths"][object_id],
        )

        mask_bool = result_mask.astype(bool)
        centroid = _compute_mask_centroid(mask_bool)
        local_crop = _make_local_crop_from_mask(current_image_path, mask_bool)
        target_center = None
        if result_card["bbox"] is not None:
            x1, y1, x2, y2 = result_card["bbox"]
            target_center = [float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)]

        skip_status = {
            "text_encoder_skipped": True,
            "exemplar_encoder_skipped": not use_exemplar_memory,
            "strict_no_online_text_encoder_requested": bool(strict_no_online_text_encoder),
            "strict_no_online_text_encoder_effective": True,
            "note": (
                "online_infer.run_memory_conditioned_inference already enforces text encoder skipping"
                if not strict_no_online_text_encoder
                else "strict mode enabled"
            ),
        }

        robot_preview = {
            "target_center": target_center,
            "mask_centroid": centroid,
            "policy_state_preview": "placeholder_only_for_future_robot_integration",
        }

        status = (
            "Online promptless inference completed. "
            f"object_id={object_id}, latency_ms={online_result['timing']['online_total_ms']:.2f}"
        )
        return (
            status,
            mask_uint8,
            overlay_image,
            result_card,
            online_result["timing"],
            skip_status,
            _memory_entry_summary(entry),
            local_crop,
            json.dumps(robot_preview, ensure_ascii=False, indent=2),
        )
    except Exception as exc:
        return (
            f"Online promptless inference failed: {exc}",
            None,
            None,
            {"error": str(exc)},
            {},
            {},
            {},
            None,
            "{}",
        )


def build_app() -> gr.Blocks:
    """
    中文：构建 Gradio 研究实验台 UI（3 个 tabs + 状态管理 + pipeline 调用绑定）。
    English: Build the Gradio research workbench UI with 3 tabs, state management, and pipeline bindings.

    Returns:
        中文：可直接 `launch` 的 Gradio Blocks 对象。English: A launchable Gradio Blocks app.
    """
    with gr.Blocks(title=APP_TITLE, css=APP_CSS, theme=gr.themes.Soft()) as demo:
        task_parse_state = gr.State({})
        memory_bank_state = gr.State({"np_entries": {}})

        with gr.Column(elem_classes=["workbench-wrap"]):
            gr.Markdown(f"## {APP_TITLE}")
            gr.Markdown(f"{APP_SUBTITLE}")

            with gr.Accordion("Runtime Configuration", open=True, elem_classes=["panel-card"]):
                with gr.Row():
                    checkpoint_path_input = gr.Textbox(
                        label="checkpoint path",
                        value=DEFAULT_CHECKPOINT_PATH,
                    )
                    bpe_path_input = gr.Textbox(
                        label="bpe path",
                        value=DEFAULT_BPE_PATH,
                    )
                with gr.Row():
                    device_input = gr.Textbox(
                        label="device (optional, empty for auto)",
                        value="",
                    )
                    output_dir_input = gr.Textbox(
                        label="output dir",
                        value=DEFAULT_OUTPUT_DIR,
                    )
                    compile_model_input = gr.Checkbox(
                        label="compile model",
                        value=False,
                    )

            with gr.Tabs():
                with gr.Tab("Tab 1 - Task / Instruction"):
                    with gr.Row():
                        with gr.Column(scale=1, elem_classes=["panel-card"]):
                            gr.Markdown("**Task Instruction Input**")
                            instruction_input = gr.Textbox(
                                label="task instruction",
                                value="open the sprite bottle cap",
                                lines=3,
                            )
                            task_scene_files = gr.File(
                                label="scene images (one or more)",
                                file_count="multiple",
                                file_types=["image"],
                                type="filepath",
                            )
                            run_task_parsing_btn = gr.Button("Run Task Parsing", variant="primary")
                            task_status_output = gr.Textbox(
                                label="status",
                                lines=2,
                                interactive=False,
                            )

                        with gr.Column(scale=1, elem_classes=["panel-card"]):
                            gr.Markdown("**Structured Task Parsing Result**")
                            task_json_output = gr.JSON(label="task parsing output")
                            task_preview_output = gr.Image(label="annotation preview", type="numpy")

                with gr.Tab("Tab 2 - Offline Memory Construction"):
                    with gr.Row():
                        with gr.Column(scale=1, elem_classes=["panel-card"]):
                            gr.Markdown("**Offline Input Controls**")
                            offline_scene_files = gr.File(
                                label="scene images (optional, fallback to Tab1 first image)",
                                file_count="multiple",
                                file_types=["image"],
                                type="filepath",
                            )
                            offline_target_np = gr.Dropdown(
                                label="target object / part",
                                choices=[],
                                allow_custom_value=True,
                            )
                            offline_candidate_prompts = gr.Textbox(
                                label="candidate prompts (one per line)",
                                lines=8,
                            )
                            offline_supervision_source = gr.Radio(
                                label="supervision source",
                                choices=[
                                    "gemini mask / bbox",
                                    "manual uploaded mask",
                                    "sam3-generated mask (placeholder)",
                                ],
                                value="gemini mask / bbox",
                            )
                            offline_manual_mask = gr.Image(
                                label="manual mask upload (optional)",
                                type="filepath",
                            )
                            build_memory_btn = gr.Button("Build Memory Bank", variant="primary")
                            offline_status_output = gr.Textbox(label="status", lines=2, interactive=False)

                            with gr.Row():
                                memory_bank_path_input = gr.Textbox(
                                    label="scene memory bank path",
                                    value=DEFAULT_MEMORY_BANK_PATH,
                                )
                            with gr.Row():
                                save_memory_btn = gr.Button("Save Memory Bank")
                                load_memory_btn = gr.Button("Load Memory Bank")
                            memory_io_status = gr.Textbox(label="save/load status", lines=2, interactive=False)

                        with gr.Column(scale=1, elem_classes=["panel-card"]):
                            gr.Markdown("**Offline Intermediate / Outputs**")
                            prompt_score_table = gr.Dataframe(
                                headers=["prompt", "mean_dice", "mean_iou", "mean_score"],
                                datatype=["str", "number", "number", "number"],
                                label="per-prompt Dice / IoU",
                            )
                            selected_prompts_output = gr.JSON(label="selected prompts")
                            source_supervision_preview = gr.Image(
                                label="source bbox / source mask", type="numpy"
                            )
                            exemplar_crop_output = gr.Image(label="exemplar crop", type="numpy")
                            entry_summary_output = gr.JSON(label="embedding status summary")
                            memory_bank_summary_output = gr.JSON(label="scene memory bank summary")

                with gr.Tab("Tab 3 - Online Inference / Robot Demo"):
                    with gr.Row():
                        with gr.Column(scale=1, elem_classes=["panel-card"]):
                            gr.Markdown("**Online Input Controls**")
                            online_image_input = gr.Image(
                                label="current RGB image",
                                type="filepath",
                            )
                            online_object_id = gr.Dropdown(
                                label="object id",
                                choices=[],
                                allow_custom_value=True,
                            )
                            online_use_exemplar = gr.Checkbox(
                                label="use exemplar memory",
                                value=True,
                            )
                            online_strict_no_text = gr.Checkbox(
                                label="strict no online text encoder",
                                value=True,
                            )
                            run_online_btn = gr.Button("Run Promptless Inference", variant="primary")
                            online_status_output = gr.Textbox(label="status", lines=2, interactive=False)

                        with gr.Column(scale=1, elem_classes=["panel-card"]):
                            gr.Markdown("**Online Outputs**")
                            online_mask_output = gr.Image(label="predicted mask", type="numpy")
                            online_overlay_output = gr.Image(label="mask overlay", type="numpy")
                            online_result_output = gr.JSON(label="result (label/bbox/score)")
                            online_latency_output = gr.JSON(label="latency / timing")
                            online_skip_output = gr.JSON(label="encoder skipping status")
                            online_entry_info_output = gr.JSON(label="current memory entry info")

                            gr.Markdown("**Robot Placeholder (Future Integration)**")
                            online_local_crop_output = gr.Image(label="local crop", type="numpy")
                            online_robot_preview_text = gr.Code(
                                label="target center / mask centroid / policy preview",
                                language="json",
                            )

        run_task_parsing_btn.click(
            fn=_handle_task_parsing,
            inputs=[instruction_input, task_scene_files, output_dir_input],
            outputs=[
                task_status_output,
                task_json_output,
                task_preview_output,
                task_parse_state,
                offline_target_np,
                offline_candidate_prompts,
            ],
        )

        offline_target_np.change(
            fn=_update_candidate_prompt_box,
            inputs=[offline_target_np, task_parse_state],
            outputs=[offline_candidate_prompts],
        )

        build_memory_btn.click(
            fn=_handle_build_memory_bank,
            inputs=[
                offline_scene_files,
                offline_target_np,
                offline_candidate_prompts,
                offline_supervision_source,
                offline_manual_mask,
                task_parse_state,
                memory_bank_state,
                checkpoint_path_input,
                bpe_path_input,
                device_input,
                compile_model_input,
                output_dir_input,
            ],
            outputs=[
                offline_status_output,
                prompt_score_table,
                selected_prompts_output,
                source_supervision_preview,
                exemplar_crop_output,
                entry_summary_output,
                memory_bank_summary_output,
                memory_bank_state,
                online_object_id,
            ],
        )

        save_memory_btn.click(
            fn=_handle_save_memory_bank,
            inputs=[memory_bank_state, memory_bank_path_input],
            outputs=[memory_io_status, memory_bank_summary_output],
        )

        load_memory_btn.click(
            fn=_handle_load_memory_bank,
            inputs=[memory_bank_path_input],
            outputs=[
                memory_io_status,
                memory_bank_summary_output,
                memory_bank_state,
                offline_target_np,
                online_object_id,
            ],
        )

        run_online_btn.click(
            fn=_handle_online_inference,
            inputs=[
                online_image_input,
                online_object_id,
                online_use_exemplar,
                online_strict_no_text,
                memory_bank_state,
                checkpoint_path_input,
                bpe_path_input,
                device_input,
                compile_model_input,
                output_dir_input,
            ],
            outputs=[
                online_status_output,
                online_mask_output,
                online_overlay_output,
                online_result_output,
                online_latency_output,
                online_skip_output,
                online_entry_info_output,
                online_local_crop_output,
                online_robot_preview_text,
            ],
        )

    return demo


def main() -> None:
    """
    中文：CLI 入口，启动 Gradio workbench。
    English: CLI entrypoint for launching the Gradio workbench.

    Returns:
        中文：无。English: None.
    """
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--host", type=str, default="127.0.0.1", help="server host")
    parser.add_argument("--port", type=int, default=7860, help="server port")
    parser.add_argument("--share", action="store_true", help="enable Gradio share link")
    args = parser.parse_args()

    demo = build_app()
    demo.queue().launch(server_name=args.host, server_port=args.port, share=bool(args.share))


if __name__ == "__main__":
    main()
