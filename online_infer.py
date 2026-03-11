from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image
import torch

from sam3.model.data_misc import FindStage
from sam3.model.sam3_image_processor import Sam3Processor

import offline_build_memory as offline


_RUNTIME: Dict[str, Any] = {}


def configure_runtime(
    checkpoint_path: str | None = None,
    bpe_path: str | None = None,
    device: str | None = None,
    compile_model: bool = False,
    output_dir: str = "outputs",
) -> None:
    """
    中文：配置在线推理运行环境。
    English: Configure runtime for online inference.

    Args:
        checkpoint_path: 中文：SAM3 权重路径。English: SAM3 checkpoint path.
        bpe_path: 中文：BPE 词表路径。English: BPE vocab path.
        device: 中文：设备字符串。English: Device string.
        compile_model: 中文：是否编译模型。English: Whether to compile model.
        output_dir: 中文：输出目录。English: Output directory.

    Returns:
        中文：无。English: None.
    """
    _RUNTIME["checkpoint_path"] = checkpoint_path
    _RUNTIME["bpe_path"] = bpe_path
    _RUNTIME["device"] = device
    _RUNTIME["compile_model"] = bool(compile_model)
    _RUNTIME["output_dir"] = output_dir



def _ensure_runtime() -> Dict[str, Any]:
    """
    中文：确保在线推理使用可用的 SAM3 模型与处理器。
    English: Ensure SAM3 model and processor are ready for online inference.

    Returns:
        中文：在线运行时上下文。English: Runtime context for online inference.
    """
    if "model" in _RUNTIME and "processor" in _RUNTIME:
        return _RUNTIME

    # 优先复用离线阶段已加载的模型，避免重复占用显存
    if "model" in offline._RUNTIME and "processor" in offline._RUNTIME:
        _RUNTIME["model"] = offline._RUNTIME["model"]
        _RUNTIME["processor"] = offline._RUNTIME["processor"]
        _RUNTIME["device"] = offline._RUNTIME["device"]
        _RUNTIME.setdefault("output_dir", offline._RUNTIME.get("output_dir", "outputs"))
        return _RUNTIME

    # 若离线模型未初始化，则按同一配置初始化一次
    offline.configure_runtime(
        checkpoint_path=_RUNTIME.get("checkpoint_path"),
        bpe_path=_RUNTIME.get("bpe_path"),
        device=_RUNTIME.get("device"),
        compile_model=bool(_RUNTIME.get("compile_model", False)),
        output_dir=_RUNTIME.get("output_dir", "outputs"),
    )
    rt = offline._ensure_runtime()
    _RUNTIME["model"] = rt["model"]
    _RUNTIME["processor"] = rt["processor"]
    _RUNTIME["device"] = rt["device"]
    _RUNTIME["output_dir"] = _RUNTIME.get("output_dir", rt.get("output_dir", "outputs"))
    return _RUNTIME



def _sync_cuda(device: torch.device) -> None:
    """
    中文：若使用 CUDA，在计时边界同步 GPU。
    English: Synchronize CUDA device at timing boundaries when needed.

    Args:
        device: 中文：当前运行设备。English: Active runtime device.

    Returns:
        中文：无。English: None.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)



def _to_device_text_outputs(text_outputs: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    """
    中文：将 memory 中缓存的文本 embedding 移动到目标设备。
    English: Move cached text embeddings from memory bank to target device.

    Args:
        text_outputs: 中文：缓存文本输出。English: Cached text outputs.
        device: 中文：目标设备。English: Target device.

    Returns:
        中文：设备上的文本输出字典。English: Device-resident text-output dict.
    """
    return {
        "language_features": text_outputs["language_features"].to(device=device, dtype=torch.float16),
        "language_mask": text_outputs["language_mask"].to(device=device, dtype=torch.bool),
        "language_embeds": text_outputs["language_embeds"].to(device=device, dtype=torch.float16),
    }



def _infer_single_np_from_state(
    state: Dict[str, Any],
    np_key: str,
    entry: Dict[str, Any],
    model,
    device: torch.device,
) -> np.ndarray:
    """
    中文：在已编码图像特征上对单个 NP 执行推理。
    English: Run inference for one NP on pre-encoded image features.

    Args:
        state: 中文：`set_image` 后的状态。English: State returned by `set_image`.
        np_key: 中文：目标 NP 名称。English: Target NP key.
        entry: 中文：该 NP 的 memory entry。English: Memory entry for the NP.
        model: 中文：SAM3 模型。English: SAM3 model.
        device: 中文：运行设备。English: Runtime device.

    Returns:
        中文：二值预测 mask。English: Binary predicted mask.
    """
    stable_text = entry["stable_text_embedding"]
    exemplar = entry["exemplar_embedding"]

    backbone_out = dict(state["backbone_out"])
    backbone_out.update(_to_device_text_outputs(stable_text["text_outputs"], device))

    find_input = FindStage(
        img_ids=torch.zeros(1, device=device, dtype=torch.long),
        text_ids=torch.zeros(1, device=device, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )

    try:
        geometric_prompt = model._get_dummy_prompt(num_prompts=1)
    except TypeError:
        geometric_prompt = model._get_dummy_prompt()

    visual_prompt_embed = exemplar["prompt_embed"].to(device=device, dtype=torch.float16)
    visual_prompt_mask = exemplar["prompt_mask"].to(device=device, dtype=torch.bool)

    prompt, prompt_mask, backbone_out = model._encode_prompt(
        backbone_out=backbone_out,
        find_input=find_input,
        geometric_prompt=geometric_prompt,
        visual_prompt_embed=visual_prompt_embed,
        visual_prompt_mask=visual_prompt_mask,
        encode_text=True,
    )
    backbone_out, encoder_out, _ = model._run_encoder(
        backbone_out=backbone_out,
        find_input=find_input,
        prompt=prompt,
        prompt_mask=prompt_mask,
    )

    out = {
        "encoder_hidden_states": encoder_out["encoder_hidden_states"],
        "prev_encoder_out": {
            "encoder_out": encoder_out,
            "backbone_out": backbone_out,
        },
    }
    out, hs = model._run_decoder(
        memory=out["encoder_hidden_states"],
        pos_embed=encoder_out["pos_embed"],
        src_mask=encoder_out["padding_mask"],
        out=out,
        prompt=prompt,
        prompt_mask=prompt_mask,
        encoder_out=encoder_out,
    )
    model._run_segmentation_heads(
        out=out,
        backbone_out=backbone_out,
        img_ids=find_input.img_ids,
        vis_feat_sizes=encoder_out["vis_feat_sizes"],
        encoder_hidden_states=out["encoder_hidden_states"],
        prompt=prompt,
        prompt_mask=prompt_mask,
        hs=hs,
    )

    h = int(state["original_height"])
    w = int(state["original_width"])
    prob = offline.build_prob_map(
        outputs=out,
        h=h,
        w=w,
        confidence_threshold=float(offline.CONCEPTBANK_PARAMS["confidence_threshold"]),
        topk_inst=int(offline.CONCEPTBANK_PARAMS["topk_inst"]),
        use_sem=bool(offline.CONCEPTBANK_PARAMS["use_sem"]),
        use_presence_instance=bool(offline.CONCEPTBANK_PARAMS["use_presence_instance"]),
    )[0]

    pred_bin = (prob >= 0.5).detach().cpu().numpy().astype(np.uint8)
    return pred_bin



def _save_mask(path: Path, mask_uint8: np.ndarray) -> None:
    """
    中文：保存二值 mask 为 PNG。
    English: Save a binary mask as PNG.

    Args:
        path: 中文：输出路径。English: Output path.
        mask_uint8: 中文：0/1 二值数组。English: 0/1 binary array.

    Returns:
        中文：无。English: None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask_uint8 * 255).astype(np.uint8), mode="L").save(path)



def _build_overlay(image_path: str, masks: Dict[str, np.ndarray], out_path: Path) -> None:
    """
    中文：将多 NP 结果可视化叠加到原图并保存。
    English: Render multi-NP masks as overlay on the original image.

    Args:
        image_path: 中文：原图路径。English: Original image path.
        masks: 中文：NP 到 mask 的映射。English: Mapping from NP key to mask.
        out_path: 中文：overlay 输出路径。English: Overlay output path.

    Returns:
        中文：无。English: None.
    """
    base = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    overlay = base.copy()
    colors = [
        np.array([255, 80, 80], dtype=np.uint8),
        np.array([80, 200, 255], dtype=np.uint8),
        np.array([80, 255, 120], dtype=np.uint8),
        np.array([255, 200, 80], dtype=np.uint8),
    ]

    for idx, (np_key, mask) in enumerate(masks.items()):
        color = colors[idx % len(colors)]
        valid = mask.astype(bool)
        overlay[valid] = color

    vis = (0.55 * base + 0.45 * overlay).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(vis, mode="RGB").save(out_path)



def fuse_prompt_embeddings(text_emb: Dict[str, Any], exemplar_emb: Dict[str, Any]) -> Dict[str, Any]:
    """
    中文：在线阶段不新增融合算法，仅做结构透传与打包。
    English: Online stage does not add custom fusion; this function only repacks inputs.

    Args:
        text_emb: 中文：稳定文本 embedding。English: Stable text embedding.
        exemplar_emb: 中文：exemplar embedding。English: Exemplar embedding.

    Returns:
        中文：透传后的融合结构。English: Pass-through fusion structure.
    """
    return {"text": text_emb, "exemplar": exemplar_emb}



def run_memory_conditioned_inference(
    image_path: str,
    memory_entry: Dict[str, Any],
) -> Dict[str, Any]:
    """
    中文：根据 memory entry 对图像执行在线推理，输出每个 NP 的 mask 与在线耗时。
    English: Run online inference conditioned on memory entries and return masks with timing.

    Args:
        image_path: 中文：输入图像路径。English: Input image path.
        memory_entry: 中文：单 NP entry 或包含 `np_entries` 的多 NP 字典。English: One NP entry or multi-NP dict with `np_entries`.

    Returns:
        中文：包含结果路径、mask 和耗时统计的字典。English: Dict containing masks, output paths and timing stats.
    """
    rt = _ensure_runtime()
    model = rt["model"]
    processor = rt["processor"]
    device = rt["device"]
    output_dir = Path(rt.get("output_dir", "outputs"))
    result_dir = output_dir / "result_masks"
    result_dir.mkdir(parents=True, exist_ok=True)

    if "np_entries" in memory_entry:
        np_entries = memory_entry["np_entries"]
    else:
        key = memory_entry.get("np_key", "target_np")
        np_entries = {key: memory_entry}

    if len(np_entries) == 0:
        raise ValueError("memory_entry has no NP entries")

    # 在线阶段强约束：禁止调用 text encoder
    original_forward_text = model.backbone.forward_text

    def _forbidden_forward_text(*args, **kwargs):
        raise RuntimeError("online inference must not call text encoder forward_text")

    model.backbone.forward_text = _forbidden_forward_text

    t0 = time.perf_counter()
    _sync_cuda(device)
    t_encode_0 = time.perf_counter()
    state = processor.set_image(Image.open(image_path).convert("RGB"))
    _sync_cuda(device)
    t_encode_1 = time.perf_counter()
    image_encode_ms = (t_encode_1 - t_encode_0) * 1000.0

    per_np_infer_ms: Dict[str, float] = {}
    pred_masks: Dict[str, np.ndarray] = {}
    out_paths: Dict[str, str] = {}

    try:
        for np_key, entry in np_entries.items():
            fused = fuse_prompt_embeddings(
                text_emb=entry["stable_text_embedding"],
                exemplar_emb=entry["exemplar_embedding"],
            )

            _sync_cuda(device)
            t_np_0 = time.perf_counter()
            pred_mask = _infer_single_np_from_state(
                state=state,
                np_key=np_key,
                entry={
                    "stable_text_embedding": fused["text"],
                    "exemplar_embedding": fused["exemplar"],
                },
                model=model,
                device=device,
            )
            _sync_cuda(device)
            t_np_1 = time.perf_counter()

            np_ms = (t_np_1 - t_np_0) * 1000.0
            per_np_infer_ms[np_key] = float(np_ms)
            pred_masks[np_key] = pred_mask

            mask_path = result_dir / f"{np_key.replace('/', '_').replace(' ', '_')}.png"
            _save_mask(mask_path, pred_mask)
            out_paths[np_key] = str(mask_path.as_posix())
    finally:
        model.backbone.forward_text = original_forward_text

    _sync_cuda(device)
    t1 = time.perf_counter()
    online_total_ms = (t1 - t0) * 1000.0

    overlay_path = output_dir / "result_overlay.png"
    _build_overlay(image_path=image_path, masks=pred_masks, out_path=overlay_path)

    timing = {
        "image_encode_ms": float(image_encode_ms),
        "per_np_infer_ms": per_np_infer_ms,
        "online_total_ms": float(online_total_ms),
        "num_np": int(len(np_entries)),
        "device": str(device),
    }
    timing_path = output_dir / "online_timing.json"
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    timing_path.write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "pred_masks": pred_masks,
        "result_mask_paths": out_paths,
        "overlay_path": str(overlay_path.as_posix()),
        "timing": timing,
        "timing_path": str(timing_path.as_posix()),
    }
