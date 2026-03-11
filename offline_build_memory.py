from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

from sam3 import build_sam3_image_model
from sam3.model.data_misc import FindStage, interpolate
from sam3.model.geometry_encoders import Prompt
from sam3.model.sam3_image_processor import Sam3Processor


CONCEPTBANK_PARAMS = {
    "confidence_threshold": 0.7,      # 置信度阈值；调高=更严格过滤低质量候选，误检更少，但太高会漏检
    "topk_inst": 10,                  # 保留的实例/候选实例数；调少=减少噪声，更适合单场景、单目标任务
    "use_sem": True,                  # 是否使用语义分支/语义信息；一般保持 True，更利于文本条件稳定发挥作用
    "use_presence_instance": True,    # 是否使用实例存在性判断；一般保持 True，可减少目标不存在时的误分割

    "cand_topk": 3,                  # 候选 prompt 进入后续排序的上限；调少=候选更干净，减少低质量 prompt 干扰
    "fuse_topk": 2,                   # 最终参与 embedding 融合的 prompt 数；调少=更偏高质量 prompt，结果通常更准

    "tau_w": 0.05,                    # 融合权重温度/平滑系数；调小=更相信高分 prompt，低分 prompt 权重更小
    "first_prompt_keep_gap": 0.02,    # 第一名 prompt 的保留分差阈值；调小=只有非常接近 top1 的 prompt 才保留
    "adaptive_keep_gap": 0.3,        # 自适应保留窗口；调小=整体保留更严格，减少“差一点但其实不准”的 prompt 混进来

    "view_weight_context": 0.9,       # 带上下文视图的权重；保留较高，因为目标有时需要场景上下文辅助识别
    "view_weight_masked": 0.1,        # 只看 mask 内目标区域的权重；调高=更重视目标自身外观，有利于区分相似干扰物
}
_RUNTIME: Dict[str, Any] = {}


def configure_runtime(
    checkpoint_path: Optional[str] = None,
    bpe_path: Optional[str] = None,
    device: Optional[str] = None,
    compile_model: bool = False,
    output_dir: str = "outputs",
) -> None:
    """
    中文：配置离线构建所需的运行环境（模型路径、设备与输出目录）。
    English: Configure runtime for offline building (model assets, device, output directory).

    Args:
        checkpoint_path: 中文：SAM3 权重路径。English: Path to SAM3 checkpoint.
        bpe_path: 中文：BPE 词表路径。English: Path to BPE vocab.
        device: 中文：运行设备，默认自动选择。English: Runtime device, auto-selected by default.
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


def _resolve_asset_path(filename: str, override: Optional[str]) -> str:
    """
    中文：解析模型资源路径，优先使用显式传参，其次搜索常见目录。
    English: Resolve asset path using explicit override first, then common local locations.

    Args:
        filename: 中文：目标文件名。English: Target filename.
        override: 中文：用户传入的覆盖路径。English: Optional override path.

    Returns:
        中文：可用文件路径。English: Resolved usable file path.
    """
    if override:
        p = Path(override).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"asset not found: {p}")
        return p.as_posix()

    candidates = [
        Path("assets") / filename,
        Path("asset") / filename,
        Path("sam3") / "assets" / filename,
        Path(filename),
    ]
    for p in candidates:
        if p.exists():
            return p.as_posix()
    raise FileNotFoundError(
        f"cannot resolve '{filename}', searched: {[str(x) for x in candidates]}"
    )


def _ensure_runtime() -> Dict[str, Any]:
    """
    中文：惰性初始化 SAM3 模型与处理器，避免重复加载。
    English: Lazily initialize SAM3 model/processor to avoid repeated loading.

    Returns:
        中文：运行时上下文。English: Runtime context dict.
    """
    if "model" in _RUNTIME and "processor" in _RUNTIME:
        return _RUNTIME

    ckpt = _resolve_asset_path("sam3.pt", _RUNTIME.get("checkpoint_path"))
    bpe = _resolve_asset_path(
        "bpe_simple_vocab_16e6.txt.gz", _RUNTIME.get("bpe_path")
    )
    device = _RUNTIME.get("device")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_sam3_image_model(
        bpe_path=bpe,
        checkpoint_path=ckpt,
        device=device,
        eval_mode=True,
        compile=bool(_RUNTIME.get("compile_model", False)),
        load_from_HF=False,
    )
    model.eval()
    processor = Sam3Processor(
        model=model,
        confidence_threshold=float(CONCEPTBANK_PARAMS["confidence_threshold"]),
        device=device,
    )

    _RUNTIME["model"] = model
    _RUNTIME["processor"] = processor
    _RUNTIME["device"] = torch.device(device)
    _RUNTIME["checkpoint_path"] = ckpt
    _RUNTIME["bpe_path"] = bpe
    _RUNTIME.setdefault("output_dir", "outputs")

    out_dir = Path(_RUNTIME["output_dir"])
    (out_dir / "offline" / "pred_masks").mkdir(parents=True, exist_ok=True)
    return _RUNTIME


def _to_pil_rgb(image_path: str) -> Image.Image:
    """
    中文：读取图片并转换为 RGB PIL。
    English: Read image and convert to RGB PIL image.

    Args:
        image_path: 中文：图像路径。English: Input image path.

    Returns:
        中文：RGB 图像。English: RGB PIL image.
    """
    return Image.open(image_path).convert("RGB")


def _load_binary_mask(mask_path: str) -> np.ndarray:
    """
    中文：读取二值 mask，输出 bool 数组。
    English: Load binary mask and return a boolean array.

    Args:
        mask_path: 中文：mask 路径。English: Path to binary mask.

    Returns:
        中文：二维 bool mask。English: 2D boolean mask.
    """
    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    return mask > 0


def _sanitize_name(name: str) -> str:
    """
    中文：将任意文本清洗为文件名安全字符串。
    English: Sanitize free-form text into file-safe name.

    Args:
        name: 中文：原始字符串。English: Raw string.

    Returns:
        中文：清洗后的文件名片段。English: Sanitized filename token.
    """
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned or "prompt"


def _soft_dice_from_prob(prob_hw: torch.Tensor, gt_mask: torch.Tensor) -> float:
    """
    中文：计算 ConceptBank Stage III 使用的 soft Dice。
    English: Compute soft Dice used in ConceptBank Stage III prompt scoring.

    Args:
        prob_hw: 中文：预测概率图 [H,W]。English: Predicted probability map [H,W].
        gt_mask: 中文：GT mask [H,W]。English: Ground-truth mask [H,W].

    Returns:
        中文：soft Dice 分数。English: Soft Dice score.
    """
    probs_f = prob_hw.float()
    gt_f = gt_mask.float()
    gt_sum = gt_f.sum().clamp_min(1e-6)
    inter = (probs_f * gt_f).sum()
    denom = probs_f.sum() + gt_sum + 1e-6
    dice = (2 * inter + 1e-6) / denom
    return float(dice.item())


def _binary_iou(prob_hw: torch.Tensor, gt_mask: torch.Tensor, thr: float = 0.5) -> float:
    """
    中文：计算二值 IoU，仅用于日志分析。
    English: Compute binary IoU for logging and analysis.

    Args:
        prob_hw: 中文：预测概率图 [H,W]。English: Predicted probability map [H,W].
        gt_mask: 中文：GT mask [H,W]。English: Ground-truth mask [H,W].
        thr: 中文：二值化阈值。English: Binarization threshold.

    Returns:
        中文：IoU 分数。English: IoU score.
    """
    pred = prob_hw >= float(thr)
    gt = gt_mask.bool()
    inter = torch.logical_and(pred, gt).sum().item()
    union = torch.logical_or(pred, gt).sum().item()
    if union <= 0:
        return 0.0
    return float(inter / union)


def _find_dim_of_size(shape: torch.Size, size: int) -> Optional[int]:
    """
    中文：在 shape 中查找等于指定 size 的维度索引。
    English: Find the dimension index in shape that matches the given size.

    Args:
        shape: 中文：张量形状。English: Tensor shape.
        size: 中文：目标维度大小。English: Target dimension size.

    Returns:
        中文：匹配维度索引或 None。English: Matched dimension index or None.
    """
    for i, s in enumerate(shape):
        if s == size:
            return i
    return None


def _align_3d_to_BTD(x: torch.Tensor, bsz: int) -> Tuple[torch.Tensor, Dict[str, int]]:
    """
    中文：将 3D 张量重排为 [B,T,D]，并返回可逆布局信息。
    English: Reorder a 3D tensor to [B,T,D] and return reversible layout metadata.

    Args:
        x: 中文：输入 3D 张量。English: Input 3D tensor.
        bsz: 中文：batch 大小。English: Batch size.

    Returns:
        中文：重排后的张量及布局信息。English: Reordered tensor and layout metadata.
    """
    if x.ndim != 3:
        raise ValueError(f"expect 3D tensor, got shape={tuple(x.shape)}")
    bdim = _find_dim_of_size(x.shape, bsz)
    if bdim is None:
        raise RuntimeError(f"cannot locate batch dim with size={bsz} in {tuple(x.shape)}")
    rem = [0, 1, 2]
    rem.remove(bdim)
    d_dim = rem[0] if x.shape[rem[0]] >= x.shape[rem[1]] else rem[1]
    t_dim = rem[1] if d_dim == rem[0] else rem[0]
    x_btd = x.permute(bdim, t_dim, d_dim).contiguous()
    layout = {"batch_dim": bdim, "token_dim": t_dim, "d_dim": d_dim}
    return x_btd, layout


def _align_mask_to_BT(x: torch.Tensor, bsz: int) -> Tuple[torch.Tensor, Dict[str, int]]:
    """
    中文：将 mask 张量重排为 [B,T]，并返回可逆布局信息。
    English: Reorder mask tensor to [B,T] and return reversible layout metadata.

    Args:
        x: 中文：输入 mask 张量。English: Input mask tensor.
        bsz: 中文：batch 大小。English: Batch size.

    Returns:
        中文：[B,T] mask 与布局信息。English: [B,T] mask and layout metadata.
    """
    x = torch.as_tensor(x).squeeze()
    if x.ndim == 1:
        if bsz != 1:
            raise RuntimeError(f"1D mask only supports bsz=1, got {bsz}")
        return x.view(1, -1).contiguous(), {"batch_dim": 0, "token_dim": 1}
    if x.ndim != 2:
        raise RuntimeError(f"mask must be 1D/2D, got {tuple(x.shape)}")

    bdim = _find_dim_of_size(x.shape, bsz)
    if bdim is None:
        raise RuntimeError(f"cannot locate batch dim {bsz} in mask {tuple(x.shape)}")
    t_dim = 1 - bdim
    return x.permute(bdim, t_dim).contiguous(), {"batch_dim": bdim, "token_dim": t_dim}


def _align_language_outputs(
    out: Dict[str, torch.Tensor], bsz: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Dict[str, int]]]:
    """
    中文：将 SAM3 文本编码输出统一对齐为 [B,T,D]/[B,T] 格式。
    English: Align SAM3 text outputs into [B,T,D]/[B,T] canonical format.

    Args:
        out: 中文：SAM3 forward_text 输出。English: SAM3 forward_text output.
        bsz: 中文：batch 大小。English: Batch size.

    Returns:
        中文：对齐后的 lf/pm/le 及布局。English: Aligned lf/pm/le and layout metadata.
    """
    lf_btd, lf_layout = _align_3d_to_BTD(out["language_features"], bsz)
    pm_bt, pm_layout = _align_mask_to_BT(out["language_mask"], bsz)
    le_btd, le_layout = _align_3d_to_BTD(out["language_embeds"], bsz)
    layout = {
        "language_features": lf_layout,
        "language_mask": pm_layout,
        "language_embeds": le_layout,
    }
    return lf_btd, pm_bt, le_btd, layout


def _to_raw_from_BTD(x_btd: torch.Tensor, layout: Dict[str, int]) -> torch.Tensor:
    """
    中文：将 [B,T,D] 张量还原到 SAM3 原布局。
    English: Restore [B,T,D] tensor back to original SAM3 layout.

    Args:
        x_btd: 中文：[B,T,D] 张量。English: [B,T,D] tensor.
        layout: 中文：布局信息。English: Layout metadata.

    Returns:
        中文：原布局张量。English: Tensor in original layout.
    """
    bd, td, dd = layout["batch_dim"], layout["token_dim"], layout["d_dim"]
    src = [0, 0, 0]
    src[bd], src[td], src[dd] = 0, 1, 2
    return x_btd.permute(*src).contiguous()


def _mask_to_raw_from_BT(x_bt: torch.Tensor, layout: Dict[str, int]) -> torch.Tensor:
    """
    中文：将 [B,T] mask 还原到 SAM3 原布局。
    English: Restore [B,T] mask back to original SAM3 layout.

    Args:
        x_bt: 中文：[B,T] mask。English: [B,T] mask tensor.
        layout: 中文：布局信息。English: Layout metadata.

    Returns:
        中文：原布局 mask。English: Mask in original layout.
    """
    bd = layout["batch_dim"]
    src = [0, 0]
    src[bd], src[1 - bd] = 0, 1
    return x_bt.permute(*src).contiguous()


def _fuse_tokens(
    selected: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    中文：按权重融合多个候选 prompt token（ConceptBank 同款 token 融合）。
    English: Fuse multiple prompt tokens with weights (ConceptBank-style token fusion).

    Args:
        selected: 中文：[(lf, pm, le, weight), ...]。English: Candidate tuples with weights.

    Returns:
        中文：融合后的 (lf, pm, le)。English: Fused (lf, pm, le).
    """
    if len(selected) == 0:
        raise ValueError("selected prompt list is empty")

    token_num = selected[0][0].shape[0]
    weights = torch.tensor([s[3] for s in selected], dtype=torch.float32)
    weights = weights / weights.sum().clamp_min(1e-6)

    device = weights.device
    w_dtype = weights.dtype  # 兼容 fp16/bf16

    lf = torch.stack([s[0].to(device=device, dtype=torch.float32) for s in selected], dim=0)
    pm = torch.stack([s[1].to(device=device, dtype=torch.bool)  for s in selected], dim=0)
    le = torch.stack([s[2].to(device=device, dtype=torch.float32) for s in selected], dim=0)

    valid = (~pm).to(device=device, dtype=w_dtype)

    denom = (weights.view(-1, 1) * valid).sum(dim=0)
    valid_f = denom > 1e-6
    pm_f = ~valid_f
    denom_safe = denom.clamp_min(1e-6).view(1, token_num, 1)
    lf_num = (weights.view(-1, 1, 1) * lf * valid.unsqueeze(-1)).sum(dim=0, keepdim=True)
    le_num = (weights.view(-1, 1, 1) * le * valid.unsqueeze(-1)).sum(dim=0, keepdim=True)

    lf_f = (lf_num / denom_safe).squeeze(0)
    le_f = (le_num / denom_safe).squeeze(0)
    return lf_f, pm_f, le_f


def _dedup_phrases(phrases: Sequence[str]) -> List[str]:
    """
    中文：对候选 prompt 去重并保留原顺序。
    English: Deduplicate candidate prompts while preserving order.

    Args:
        phrases: 中文：候选字符串序列。English: Candidate string sequence.

    Returns:
        中文：去重后的列表。English: Deduplicated list.
    """
    out: List[str] = []
    seen = set()
    for p in phrases:
        key = " ".join(p.strip().lower().split())
        if not key:
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(p.strip())
    return out


def _normalize_box_xyxy_to_cxcywh(
    box_xyxy: Tuple[int, int, int, int], width: int, height: int
) -> Tuple[float, float, float, float]:
    """
    中文：将像素坐标框 [x1,y1,x2,y2] 转换为归一化 [cx,cy,w,h]。
    English: Convert pixel box [x1,y1,x2,y2] to normalized [cx,cy,w,h].

    Args:
        box_xyxy: 中文：像素坐标框。English: Pixel-space xyxy box.
        width: 中文：图像宽度。English: Image width.
        height: 中文：图像高度。English: Image height.

    Returns:
        中文：归一化 cxcywh。English: Normalized cxcywh tuple.
    """
    x1, y1, x2, y2 = box_xyxy
    bw = max(1, x2 - x1 + 1)
    bh = max(1, y2 - y1 + 1)
    cx = (x1 + x2 + 1.0) / (2.0 * float(width))
    cy = (y1 + y2 + 1.0) / (2.0 * float(height))
    nw = bw / float(width)
    nh = bh / float(height)
    return (
        float(np.clip(cx, 0.0, 1.0)),
        float(np.clip(cy, 0.0, 1.0)),
        float(np.clip(nw, 0.0, 1.0)),
        float(np.clip(nh, 0.0, 1.0)),
    )


def _bbox_from_mask(mask_bool: np.ndarray) -> Tuple[int, int, int, int]:
    """
    中文：从二值 mask 中提取最小外接框。
    English: Extract tight bounding box from binary mask.

    Args:
        mask_bool: 中文：二维 bool mask。English: 2D boolean mask.

    Returns:
        中文：像素坐标框 [x1,y1,x2,y2]。English: Pixel-space box [x1,y1,x2,y2].
    """
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        raise ValueError("mask is empty, cannot build exemplar bbox")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


@torch.inference_mode()
def build_prob_map(
    outputs: Dict[str, torch.Tensor],
    h: int,
    w: int,
    confidence_threshold: float,
    topk_inst: int,
    use_sem: bool = True,
    use_presence_instance: bool = True,
) -> torch.Tensor:
    """
    中文：将 SAM3 detector 输出转换为每个 prompt 的像素概率图（ConceptBank 同款参数）。
    English: Convert SAM3 detector outputs into per-prompt pixel probability maps.

    Args:
        outputs: 中文：SAM3 `forward_grounding` 输出。English: SAM3 `forward_grounding` output dict.
        h: 中文：目标高度。English: Target height.
        w: 中文：目标宽度。English: Target width.
        confidence_threshold: 中文：实例筛选阈值。English: Instance score threshold.
        topk_inst: 中文：实例 top-k。English: Top-k instances.
        use_sem: 中文：是否融合语义头。English: Whether to use semantic head output.
        use_presence_instance: 中文：是否乘 presence 分数。English: Whether to apply presence score.

    Returns:
        中文：[B,H,W] 概率图。English: [B,H,W] probability map tensor.
    """
    pres = outputs["presence_logit_dec"].sigmoid().view(-1)

    pl = outputs["pred_logits"]
    if pl.ndim == 3 and pl.size(-1) == 1:
        pl = pl.squeeze(-1)
    scores = pl.sigmoid()

    pm = outputs["pred_masks"]
    if pm.ndim == 5 and pm.size(2) == 1:
        pm = pm.squeeze(2)

    sem_up = None
    if use_sem and ("semantic_seg" in outputs):
        sem = outputs["semantic_seg"]
        sem_up = interpolate(sem, (h, w), mode="bilinear", align_corners=False).sigmoid().squeeze(1)

    out_maps = []
    batch = scores.shape[0]
    for b in range(batch):
        s = scores[b]
        masks_b = pm[b]

        if topk_inst > 0 and s.numel() > topk_inst:
            val, idx = torch.topk(s, k=topk_inst, largest=True)
            s = val
            masks_b = masks_b[idx]

        if use_presence_instance:
            s = s * pres[b]

        keep = s > confidence_threshold
        inst_map = torch.zeros((h, w), device=masks_b.device, dtype=torch.float32)

        if keep.any():
            masks_k = masks_b[keep]
            scores_k = s[keep]
            masks_up = interpolate(
                masks_k.unsqueeze(1),
                (h, w),
                mode="bilinear",
                align_corners=False,
            ).sigmoid().squeeze(1)
            inst_map = (masks_up * scores_k.view(-1, 1, 1)).amax(dim=0)

        if sem_up is not None:
            sem_val = sem_up[b] * pres[b]
            inst_map = torch.max(inst_map, sem_val)

        out_maps.append(inst_map)

    return torch.stack(out_maps, dim=0)


def generate_candidate_prompts(object_id: str) -> List[str]:
    """
    中文：为给定 NP 生成本地候选 prompts（可替换 MLLM 扩展接口的默认实现）。
    English: Generate local candidate prompts for one NP (default fallback for MLLM expansion).

    Args:
        object_id: 中文：目标 NP。English: Target NP key.

    Returns:
        中文：候选 prompt 列表。English: Candidate prompt list.
    """
    np_key = object_id.strip()
    base = [np_key]

    tokens = np_key.split()
    with_attr = [np_key]
    if len(tokens) == 1:
        with_attr += [f"{tokens[0]} object", f"{tokens[0]} instance"]
    else:
        head = tokens[-1]
        with_attr += [
            f"{np_key} object",
            f"target {np_key}",
            f"{head} of {np_key}",
        ]

    synonyms = {
        "bottle": ["drink bottle", "plastic bottle", "soda bottle"],
        "cap": ["bottle cap", "top cap", "lid"],
        "sprite": ["sprite bottle", "green soda bottle", "soft drink bottle"],
    }
    expanded: List[str] = []
    for tk in tokens:
        if tk.lower() in synonyms:
            expanded.extend(synonyms[tk.lower()])

    return _dedup_phrases(base + with_attr + expanded)


def evaluate_prompt_with_sam3(
    image_paths: Sequence[str],
    mask_paths: Sequence[str],
    prompt: str,
) -> Dict[str, Any]:
    """
    中文：对一个候选 prompt 执行离线评估，输出 Dice/IoU 与预测 mask 路径。
    English: Evaluate one candidate prompt offline and return Dice/IoU with saved masks.

    Args:
        image_paths: 中文：图像路径列表。English: List of image paths.
        mask_paths: 中文：GT mask 路径列表。English: List of GT mask paths.
        prompt: 中文：候选 prompt。English: Candidate prompt text.

    Returns:
        中文：包含平均分和逐样本指标的字典。English: Dict with mean score and per-sample metrics.
    """
    if len(image_paths) != len(mask_paths):
        raise ValueError("image_paths and mask_paths must have identical length")

    rt = _ensure_runtime()
    model = rt["model"]
    processor = rt["processor"]
    device = rt["device"]
    out_dir = Path(rt["output_dir"]) / "offline" / "pred_masks"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics: List[Dict[str, Any]] = []
    for idx, (img_path, m_path) in enumerate(zip(image_paths, mask_paths)):
        image = _to_pil_rgb(str(img_path))
        gt_mask_np = _load_binary_mask(str(m_path))
        gt_mask = torch.from_numpy(gt_mask_np.astype(np.float32)).to(device)

        state = processor.set_image(image)
        text_out = model.backbone.forward_text([prompt], device=str(device))
        state["backbone_out"].update(text_out)

        try:
            geo_prompt = model._get_dummy_prompt(num_prompts=1)
        except TypeError:
            geo_prompt = model._get_dummy_prompt()

        find_input = FindStage(
            img_ids=torch.zeros(1, device=device, dtype=torch.long),
            text_ids=torch.zeros(1, device=device, dtype=torch.long),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )

        outputs = model.forward_grounding(
            backbone_out=state["backbone_out"],
            find_input=find_input,
            geometric_prompt=geo_prompt,
            find_target=None,
        )

        prob = build_prob_map(
            outputs=outputs,
            h=int(gt_mask.shape[-2]),
            w=int(gt_mask.shape[-1]),
            confidence_threshold=float(CONCEPTBANK_PARAMS["confidence_threshold"]),
            topk_inst=int(CONCEPTBANK_PARAMS["topk_inst"]),
            use_sem=bool(CONCEPTBANK_PARAMS["use_sem"]),
            use_presence_instance=bool(CONCEPTBANK_PARAMS["use_presence_instance"]),
        )[0]

        dice = _soft_dice_from_prob(prob, gt_mask)
        iou = _binary_iou(prob, gt_mask, thr=0.5)
        score = 0.5 * dice + 0.5 * iou

        pred_bin = (prob >= 0.5).detach().cpu().numpy().astype(np.uint8) * 255
        pred_name = f"{idx:03d}_{_sanitize_name(prompt)}.png"
        Image.fromarray(pred_bin).save(out_dir / pred_name)

        metrics.append(
            {
                "image_path": str(img_path),
                "mask_path": str(m_path),
                "pred_mask_path": str((out_dir / pred_name).as_posix()),
                "dice": float(dice),
                "iou": float(iou),
                "score": float(score),
            }
        )

    mean_dice = float(np.mean([m["dice"] for m in metrics])) if metrics else 0.0
    mean_iou = float(np.mean([m["iou"] for m in metrics])) if metrics else 0.0
    mean_score = float(np.mean([m["score"] for m in metrics])) if metrics else 0.0
    return {
        "prompt": prompt,
        "mean_dice": mean_dice,
        "mean_iou": mean_iou,
        "mean_score": mean_score,
        "samples": metrics,
    }


def build_stable_text_embedding(
    candidate_prompts: Sequence[str],
    image_paths: Sequence[str],
    mask_paths: Sequence[str],
) -> Dict[str, Any]:
    """
    中文：按 ConceptBank Stage III 流程构建稳定文本 embedding。
    English: Build stable text embedding following ConceptBank Stage III procedure.

    Args:
        candidate_prompts: 中文：候选 prompt 列表。English: Candidate prompt list.
        image_paths: 中文：图像路径列表。English: Image paths.
        mask_paths: 中文：GT mask 路径列表。English: GT mask paths.

    Returns:
        中文：稳定文本 embedding 与评分信息。English: Stable text embedding and score details.
    """
    rt = _ensure_runtime()
    model = rt["model"]
    device = rt["device"]

    prompts = _dedup_phrases(candidate_prompts)
    if len(prompts) == 0:
        raise ValueError("candidate_prompts is empty")
    prompts = prompts[: int(CONCEPTBANK_PARAMS["cand_topk"])]

    score_rows: List[Dict[str, Any]] = []
    for p in prompts:
        row = evaluate_prompt_with_sam3(image_paths=image_paths, mask_paths=mask_paths, prompt=p)
        score_rows.append(row)

    prompt_scores = [float(r["mean_dice"]) for r in score_rows]  # ConceptBank Stage III 以 Dice 进行排序

    text_out = model.backbone.forward_text(prompts, device=str(device))
    lf_btd, pm_bt, le_btd, layout = _align_language_outputs(text_out, bsz=len(prompts))

    keep_idx = list(range(min(len(prompts), int(CONCEPTBANK_PARAMS["fuse_topk"]))))
    if len(keep_idx) == 0:
        raise RuntimeError("no prompts available for fusion")

    order = sorted(keep_idx, key=lambda i: prompt_scores[i], reverse=True)
    top = order[: max(1, len(order))]

    # 按 ConceptBank 规则保留第一个 prompt（通常是原始类名）
    if 0 not in top and prompt_scores[0] >= prompt_scores[top[0]] - float(CONCEPTBANK_PARAMS["first_prompt_keep_gap"]):
        top = [0] + top[:-1]

    max_s = max(prompt_scores[i] for i in top)
    top_valid = [
        i for i in top if prompt_scores[i] >= max_s - float(CONCEPTBANK_PARAMS["adaptive_keep_gap"])
    ]
    if len(top_valid) == 0:
        top_valid = top

    score_tensor = torch.tensor([prompt_scores[i] for i in top_valid], dtype=torch.float32)
    weights = torch.softmax(score_tensor / float(CONCEPTBANK_PARAMS["tau_w"]), dim=0).tolist()

    selected: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = []
    chosen_prompts: List[Dict[str, Any]] = []
    for idx, w in zip(top_valid, weights):
        selected.append((lf_btd[idx], pm_bt[idx], le_btd[idx], float(w)))
        chosen_prompts.append(
            {
                "prompt": prompts[idx],
                "weight": float(w),
                "dice_score": float(prompt_scores[idx]),
            }
        )

    lf_f, pm_f, le_f = _fuse_tokens(selected)
    lf_raw = _to_raw_from_BTD(lf_f.unsqueeze(0).to(device), layout["language_features"]).cpu().half()
    pm_raw = _mask_to_raw_from_BT(pm_f.unsqueeze(0).to(device), layout["language_mask"]).cpu().bool()
    le_raw = _to_raw_from_BTD(le_f.unsqueeze(0).to(device), layout["language_embeds"]).cpu().half()

    return {
        "text_outputs": {
            "language_features": lf_raw,
            "language_mask": pm_raw,
            "language_embeds": le_raw,
        },
        "text_batch_dim": {k: int(layout[k]["batch_dim"]) for k in layout},
        "selected_prompts": chosen_prompts,
        "prompt_scores": score_rows,
        "params": {k: v for k, v in CONCEPTBANK_PARAMS.items()},
    }


def build_exemplar_embedding(image_path: str, mask_path: str) -> Dict[str, Any]:
    """
    中文：从原图与 mask 的 bbox 构建 exemplar embedding（不裁剪图像）。
    English: Build exemplar embedding from full image and mask-derived bbox (no cropping).

    Args:
        image_path: 中文：图像路径。English: Input image path.
        mask_path: 中文：二值 mask 路径。English: Binary mask path.

    Returns:
        中文：可直接在线注入的 exemplar embedding。English: Exemplar embedding ready for online injection.
    """
    rt = _ensure_runtime()
    model = rt["model"]
    processor = rt["processor"]
    device = rt["device"]

    image = _to_pil_rgb(image_path)
    mask_bool = _load_binary_mask(mask_path)
    h, w = mask_bool.shape
    box_xyxy = _bbox_from_mask(mask_bool)
    cx, cy, bw, bh = _normalize_box_xyxy_to_cxcywh(box_xyxy, width=w, height=h)

    state = processor.set_image(image)
    # _encode_prompt 内部仍会读取 language_features，因此离线注入一个 dummy 文本
    dummy_text = model.backbone.forward_text(["visual"], device=str(device))
    state["backbone_out"].update(dummy_text)

    box_embeddings = torch.tensor([[[cx, cy, bw, bh]]], device=device, dtype=torch.float32)
    box_mask = torch.zeros((1, 1), device=device, dtype=torch.bool)
    box_labels = torch.ones((1, 1), device=device, dtype=torch.long)
    geo_prompt = Prompt(
        box_embeddings=box_embeddings,
        box_mask=box_mask,
        box_labels=box_labels,
    )

    find_input = FindStage(
        img_ids=torch.zeros(1, device=device, dtype=torch.long),
        text_ids=torch.zeros(1, device=device, dtype=torch.long),
        input_boxes=None,
        input_boxes_mask=None,
        input_boxes_label=None,
        input_points=None,
        input_points_mask=None,
    )

    exemplar_prompt, exemplar_mask, _ = model._encode_prompt(
        backbone_out=state["backbone_out"],
        find_input=find_input,
        geometric_prompt=geo_prompt,
        encode_text=False,
    )

    return {
        "prompt_embed": exemplar_prompt.detach().cpu().half(),
        "prompt_mask": exemplar_mask.detach().cpu().bool(),
        "bbox_xyxy": [int(v) for v in box_xyxy],
        "bbox_cxcywh_norm": [float(cx), float(cy), float(bw), float(bh)],
        "source": {
            "image_path": str(image_path),
            "mask_path": str(mask_path),
        },
    }


def build_memory_bank_for_object(
    object_id: str,
    image_paths: Sequence[str],
    mask_paths: Sequence[str],
    candidate_prompts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    中文：为单个 NP 构建 memory entry（包含 stable text + exemplar 两类 embedding）。
    English: Build memory entry for one NP (stable text + exemplar embeddings).

    Args:
        object_id: 中文：目标 NP。English: Target NP key.
        image_paths: 中文：图像列表。English: Image paths.
        mask_paths: 中文：对应 mask 列表。English: Mask paths.
        candidate_prompts: 中文：可选外部候选 prompt。English: Optional external candidate prompts.

    Returns:
        中文：单 NP memory entry。English: Single-NP memory entry.
    """
    if len(image_paths) == 0 or len(mask_paths) == 0:
        raise ValueError("image_paths and mask_paths must be non-empty")
    if len(image_paths) != len(mask_paths):
        raise ValueError("image_paths and mask_paths must have identical length")

    prompts = (
        _dedup_phrases(candidate_prompts)
        if candidate_prompts is not None and len(candidate_prompts) > 0
        else generate_candidate_prompts(object_id)
    )

    stable_text = build_stable_text_embedding(
        candidate_prompts=prompts,
        image_paths=image_paths,
        mask_paths=mask_paths,
    )
    exemplar = build_exemplar_embedding(image_paths[0], mask_paths[0])

    return {
        "np_key": object_id,
        "stable_text_embedding": stable_text,
        "exemplar_embedding": exemplar,
    }


def dump_offline_prompt_scores(
    score_rows: List[Dict[str, Any]],
    path: str = "outputs/offline_prompt_scores.json",
) -> None:
    """
    中文：将离线 prompt 评分结果写入 JSON，方便复现实验与排查。
    English: Dump offline prompt scoring logs to JSON for reproducibility and debugging.

    Args:
        score_rows: 中文：评分结果列表。English: Prompt scoring result list.
        path: 中文：输出 JSON 路径。English: Output JSON path.

    Returns:
        中文：无。English: None.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "params": CONCEPTBANK_PARAMS,
        "rows": score_rows,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
