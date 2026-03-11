from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch


REQUIRED_ENTRY_KEYS = ("stable_text_embedding", "exemplar_embedding")


def _validate_memory_bank(bank: Dict[str, Any]) -> None:
    """
    中文：校验内存中的 memory bank 结构，确保包含按 NP 组织的两类 embedding。
    English: Validate in-memory memory-bank schema and ensure each NP entry contains two embeddings.

    Args:
        bank: 中文：待校验的 memory bank 字典。English: Memory-bank dictionary to validate.

    Returns:
        中文：无返回，校验失败时抛出异常。English: None, raises on invalid schema.
    """
    if not isinstance(bank, dict):
        raise TypeError("memory bank must be a dict")
    if "np_entries" not in bank or not isinstance(bank["np_entries"], dict):
        raise ValueError("memory bank must contain dict key 'np_entries'")

    for np_key, entry in bank["np_entries"].items():
        if not isinstance(np_key, str) or not np_key.strip():
            raise ValueError("each NP key must be a non-empty string")
        if not isinstance(entry, dict):
            raise ValueError(f"entry for NP '{np_key}' must be a dict")
        for k in REQUIRED_ENTRY_KEYS:
            if k not in entry:
                raise ValueError(f"entry for NP '{np_key}' missing key '{k}'")


def save_memory_bank(bank: Dict[str, Any], path: str) -> None:
    """
    中文：将 memory bank 保存到磁盘（接口保留，支持 torch 原生序列化）。
    English: Save memory bank to disk (kept as required API, uses torch serialization).

    Args:
        bank: 中文：内存中的 memory bank。English: In-memory memory bank.
        path: 中文：输出文件路径。English: Output file path.

    Returns:
        中文：无。English: None.
    """
    _validate_memory_bank(bank)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, out_path)


def load_memory_bank(path: str) -> Dict[str, Any]:
    """
    中文：从磁盘加载 memory bank 并做结构校验。
    English: Load memory bank from disk and validate schema.

    Args:
        path: 中文：memory bank 文件路径。English: Path to memory-bank file.

    Returns:
        中文：加载后的 memory bank。English: Loaded memory-bank dictionary.
    """
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"memory bank file not found: {in_path}")
    bank = torch.load(in_path, map_location="cpu")
    _validate_memory_bank(bank)
    return bank


def get_memory_entry(bank: Dict[str, Any], object_id: str) -> Dict[str, Any]:
    """
    中文：按 object_id（即 NP 文本）检索对应 memory entry。
    English: Fetch memory entry by object_id (treated as NP key).

    Args:
        bank: 中文：memory bank。English: Memory bank.
        object_id: 中文：对象 ID/NP key。English: Object ID or NP key.

    Returns:
        中文：对应 NP 的 memory entry。English: Memory entry for the target NP.
    """
    _validate_memory_bank(bank)
    if object_id not in bank["np_entries"]:
        available = sorted(list(bank["np_entries"].keys()))
        raise KeyError(f"NP '{object_id}' not found in memory bank, available={available}")
    return bank["np_entries"][object_id]
