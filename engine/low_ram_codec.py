"""
low_ram_codec.py — <=1 GB Peak-RAM Streaming Balanced Base-3 & Base-5 Converter.

Design goals:
- ZERO `import torch` required for .safetensors checkpoints (saves ~350-450 MB RSS upfront).
- Direct-seek chunked streaming (zero mmap working-set bloat), dynamically sizing every row
  chunk to stay inside a strict byte budget (default 16 MB raw weights/chunk, configurable
  max RAM budget <= 1024 MB).
- Supports BOTH:
  1. Lossless Exact mode (LQS2_STREAM, precision_idx == 4):
     Bit-exact IEEE-754 BF16/FP16/FP32 encoding & disk read-back verification
     (raw_bits_mismatch == 0), preserving -0.0 signs, subnormals, NaN/Inf, and sparse
     >56-bit outliers. Works in Base-3 (smallest lossless) and Base-5 (fewer digit passes).
  2. Fast Packed Runtime mode (LQP1_PACKED, precision_idx in 0..3):
     Slider-controlled MSB-first Balanced Base-3 or Base-5 packed weights (G=128 per-group
     FP32 scale, D in {1, 2, 3, 4} digits) for fast low-VRAM/RAM native C/CUDA inference,
     measuring real relative L2 error during conversion and writing it into the receipt.
- Works at full vectorized speed when NumPy is installed AND falls back cleanly to pure
  Python stdlib so the entire pipeline can be tested & verified anywhere.

WORK IN PROGRESS - findings to keep (measured 2026-12-30 unless marked; see FINDINGS.md):
- Changing base loses nothing; cutting digits does. With the power-of-two shift taken out first,
  every BF16 weight is exact in at most 4 base-5 digits or 6 base-3 digits.
- ZERO-SKIP: real weights have many zero digits (38.5% in base 3, 27.6% in base 5, groups of 16).
  Not storing them takes exact base 3 from 18.1 to 15.6 bits per weight, below the original 16.
  Random test data hides this, so always measure on real weights.
- OWN SHIFT PER WEIGHT beats a shared group shift: 13.45 bits per weight, exact and runnable.
- SPILLOVER: three base-5 digits share 7 bits (125 of 128 combinations), and rare deep shifts go
  to a stream shared by the row: 12.3 bits. All of Qwen3-1.7B: 4.063 GB to 3.107 GB, 0 wrong bits.
  Neither of these two formats is in this file yet.
"""
from __future__ import annotations

import array
import ctypes
import gc
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

# Container magic constants
LQS_MAGIC_V3 = b"LQSP3\x00\x00\x00"   # Lossless streaming container (footer manifest)
LQS_FOOTER_V3 = b"LQSP3END"
LQP_MAGIC_V1 = b"LQPP1\x00\x00\x00"   # Packed fast-runtime container (footer manifest)
LQP_FOOTER_V1 = b"LQPP1END"
TRAILER_BYTES = 24                    # <QQ8s (manifest_offset, manifest_len, footer_magic)

DEFAULT_GROUP_SIZE_LOSSLESS = 16
DEFAULT_GROUP_SIZE_PACKED = 128
DEFAULT_RAM_BUDGET_MB = 1024
MAX_EXACT_BITS = 56                   # Safe headroom inside signed int64 for Base-3 & Base-5

# 5-stop Slider Specification: Fast/Compact (idx=0) <---> Lossless Exact (idx=4)
# Note: Packed ratios below are exact BF16 reference ratios (linear_bytes); the GUI computes
# exact model-specific sizes from linear_params & sampled lossless ratios when scanned.
SLIDER_STOPS: List[Dict[str, object]] = [
    {
        "idx": 0,
        "id": "ultra_d1",
        "label": "Ultra-Compact D=1 (QAT / Native Only — LOSSY)",
        "short": "D=1 Ultra",
        "is_lossless": False,
        "digits_b3": 1,
        "digits_b5": 1,
        "group_size": 128,
        "ratio_b3": 0.141,   # 2 bits/trit + G=128 fp32 scale (~0.281 B/w vs 2 B/w BF16)
        "ratio_b5": 0.266,   # 4 bits/digit + G=128 fp32 scale (~0.531 B/w vs 2 B/w BF16)
        "speed_hint": "Base-3: 3 levels (2.25 bpw) | Base-5: 5 levels (4.25 bpw) — speed not measured on this PC",
        "warning": "POST-HOC WARNING: Naive RTN D=1 needs native training or QAT for coherent LLM text.",
    },
    {
        "idx": 1,
        "id": "compact_d2",
        "label": "Fast Compact D=2 (Balanced Size — LOSSY)",
        "short": "D=2 Fast",
        "is_lossless": False,
        "digits_b3": 2,
        "digits_b5": 2,
        "group_size": 128,
        "ratio_b3": 0.266,   # 4.25 bpw (~0.531 B/w vs 2 B/w BF16)
        "ratio_b5": 0.516,   # 8.25 bpw (~1.031 B/w vs 2 B/w BF16)
        "speed_hint": "Base-3: 9 levels (4.25 bpw) | Base-5: 25 levels (8.25 bpw) — speed not measured on this PC",
        "warning": "Coherent post-hoc in Base-5 (25 levels); Base-3 D=2 (9 levels) may need D=3 or QAT.",
    },
    {
        "idx": 2,
        "id": "balanced_d3",
        "label": "High-Fidelity D=3 (Near-Original Runtime — LOSSY)",
        "short": "D=3 Quality",
        "is_lossless": False,
        "digits_b3": 3,
        "digits_b5": 3,
        "group_size": 128,
        "ratio_b3": 0.391,   # 6.25 bpw (~0.781 B/w vs 2 B/w BF16)
        "ratio_b5": 0.766,   # 12.25 bpw (~1.531 B/w vs 2 B/w BF16)
        "speed_hint": "Base-3: 27 levels (6.25 bpw) | Base-5: 125 levels (12.25 bpw) — speed not measured on this PC",
        "warning": "High post-hoc fidelity (Base-5: 125 levels, Base-3: 27 levels).",
    },
    {
        "idx": 3,
        "id": "near_exact_d4",
        "label": "Ultra-Fidelity D=4 (Precision Runtime — LOSSY)",
        "short": "D=4 Precision",
        "is_lossless": False,
        "digits_b3": 4,
        "digits_b5": 4,
        "group_size": 128,
        "ratio_b3": 0.516,   # 8.25 bpw (~1.031 B/w vs 2 B/w BF16)
        "ratio_b5": 1.016,   # 16.25 bpw (~2.031 B/w vs 2 B/w BF16)
        "speed_hint": "Base-3: 81 levels (8.25 bpw) | Base-5: 625 levels (16.25 bpw) — speed not measured on this PC",
        "warning": "Near-lossless runtime weights; exact bit-for-bit restore requires Lossless stop.",
    },
    {
        "idx": 4,
        "id": "lossless_exact",
        "label": "Lossless Exact (Bit-Identical — raw_bits_mismatch = 0)",
        "short": "Lossless Exact",
        "is_lossless": True,
        "digits_b3": None,
        "digits_b5": None,
        "group_size": 16,
        "ratio_b3": None,    # Model-dependent (measured by sampling during scan)
        "ratio_b5": None,    # Model-dependent (measured by sampling during scan)
        "speed_hint": "Bit-exact LQS3 storage & restore (0 raw-bit diffs verified from disk; size varies by model)",
        "warning": "",
    },
]

_ST_DTYPE_BYTES: Dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}

_FLOAT_DTYPES = {"BF16", "F16", "F32"}


class ConversionCancelled(RuntimeError):
    """Raised cleanly when the user cancels a streaming conversion."""


class RamBudgetExceeded(MemoryError):
    """Raised if live RSS breaches the configured hard RAM limit."""


def get_process_rss_mb() -> Tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using OS counters on Windows or Linux/macOS."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            psapi = ctypes.WinDLL("psapi")
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return (
                    float(pmc.WorkingSetSize) / (1024.0 * 1024.0),
                    float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0),
                )
        except Exception:
            pass
    else:
        cur_mb = 0.0
        peak_mb = 0.0
        try:
            status_p = Path("/proc/self/status")
            if status_p.is_file():
                for line in status_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.startswith("VmRSS:"):
                        cur_mb = float(line.split()[1]) / 1024.0
                    elif line.startswith("VmHWM:"):
                        peak_mb = float(line.split()[1]) / 1024.0
        except Exception:
            pass
        if peak_mb <= 0.0:
            try:
                import resource
                ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                peak_mb = float(ru) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0)
            except Exception:
                pass
        return cur_mb if cur_mb > 0.0 else peak_mb, peak_mb
    return 0.0, 0.0


def is_inside_or_equal(target: Path, source: Path) -> bool:
    """Strict read-only safety check: refuse writing inside or onto the source path."""
    t_res = target.resolve()
    s_res = source.resolve()
    if t_res == s_res:
        return True
    if s_res.is_dir():
        try:
            t_res.relative_to(s_res)
            return True
        except ValueError:
            return False
    return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().upper()


# ---------------------------------------------------------------------------
# Zero-Torch Direct-Seek Safetensors Scanner & Row-Chunk Reader
# ---------------------------------------------------------------------------

def resolve_safetensors_files(source_path: Path) -> List[Path]:
    if source_path.is_file():
        if source_path.suffix.lower() != ".safetensors":
            raise ValueError(
                f"Low-RAM direct streamer requires .safetensors (got {source_path.suffix}). "
                "Convert legacy .pt/.bin to .safetensors first to keep peak RAM <= 1 GB."
            )
        return [source_path]
    if not source_path.is_dir():
        raise FileNotFoundError(f"Source path not found: {source_path}")
    files = sorted(source_path.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in: {source_path}")
    return files


def read_safetensors_header(fp: Path) -> Tuple[dict, int]:
    with fp.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"Truncated safetensors header length in {fp}")
        hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
        if hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Suspicious safetensors header size ({hdr_len} bytes) in {fp}")
        hdr_bytes = f.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors header body in {fp}")
    return json.loads(hdr_bytes.decode("utf-8")), 8 + int(hdr_len)


def _estimate_kv_bytes_per_token_from_config(src_dir: Path) -> Tuple[Optional[int], Optional[dict]]:
    """Compute exact BF16/FP16 KV-cache bytes per token from sibling config.json (if present)."""
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        return None, None
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None

    # Unwrap multimodal/Omni text_config if present
    sub = raw
    if isinstance(raw.get("thinker_config"), dict):
        sub = raw["thinker_config"].get("text_config") or raw["thinker_config"]
    elif isinstance(raw.get("text_config"), dict):
        sub = raw["text_config"]

    layers = sub.get("num_hidden_layers") or sub.get("n_layer")
    n_heads = sub.get("num_attention_heads") or sub.get("n_head")
    hidden = sub.get("hidden_size") or sub.get("n_embd")
    kv_heads = sub.get("num_key_value_heads") or n_heads
    head_dim = sub.get("head_dim")
    if head_dim is None and hidden and n_heads:
        head_dim = int(hidden) // max(1, int(n_heads))
    if not (layers and kv_heads and head_dim):
        return None, None

    # 2 (K + V) * layers * kv_heads * head_dim * 2 bytes (BF16/FP16 KV cache)
    bytes_per_tok = 2 * int(layers) * int(kv_heads) * int(head_dim) * 2
    return bytes_per_tok, {
        "num_hidden_layers": int(layers),
        "num_key_value_heads": int(kv_heads),
        "head_dim": int(head_dim),
    }


def _sample_lossless_ratios(tensors: List[dict], sample_bytes_budget: int = 16384) -> Tuple[Optional[float], Optional[float]]:
    """Measure real Base-3 & Base-5 lossless ratios on a small slice of actual model weights (<20 ms)."""
    float_tensors = [t for t in tensors if t["dtype"] in _FLOAT_DTYPES and t["nbytes"] >= 64]
    if not float_tensors:
        return None, None
    # Pick up to 4 representative float tensors (largest first)
    float_tensors.sort(key=lambda t: t["nbytes"], reverse=True)
    picks = float_tensors[:4]
    per_pick = max(256, sample_bytes_budget // len(picks))

    raw_total = 0
    b3_total = 0
    b5_total = 0
    for t in picks:
        dt = t["dtype"]
        eb = _ST_DTYPE_BYTES[dt]
        # Align read length to a whole number of 16-element groups
        group_bytes = eb * DEFAULT_GROUP_SIZE_LOSSLESS
        take = min(t["nbytes"], max(group_bytes, (per_pick // group_bytes) * group_bytes))
        take = (take // eb) * eb
        if take <= 0:
            continue
        # Sample near the middle of the tensor to avoid sparse edge padding
        mid_off = ((max(0, t["nbytes"] - take) // 2) // eb) * eb
        try:
            with Path(t["file"]).open("rb") as fh:
                fh.seek(int(t["abs_offset"]) + mid_off)
                sample_raw = fh.read(take)
        except OSError:
            continue
        if len(sample_raw) != take:
            continue
        blob3, _ = _pack_lossless_chunk(sample_raw, dt, base=3, group_size=DEFAULT_GROUP_SIZE_LOSSLESS)
        blob5, _ = _pack_lossless_chunk(sample_raw, dt, base=5, group_size=DEFAULT_GROUP_SIZE_LOSSLESS)
        raw_total += len(sample_raw)
        b3_total += len(blob3)
        b5_total += len(blob5)

    if raw_total <= 0:
        return None, None
    return (b3_total / raw_total), (b5_total / raw_total)


_NON_LINEAR_NAME_TOKENS = ("embed", "lm_head", "wte", "wpe", "freqs", "rotary", "shared")


def quick_scan_safetensors(source_path: str | Path) -> dict:
    """Instant (<100 ms, <10 MB RAM) read-only safetensors metadata scan + honest KV & lossless sample."""
    p = Path(source_path)
    files = resolve_safetensors_files(p)
    tensors: List[dict] = []
    seen_names: set[str] = set()
    dtype_counts: Dict[str, int] = {}
    dtype_bytes: Dict[str, int] = {}
    total_params = 0
    total_bytes = 0
    linear_bytes = 0
    linear_params = 0

    for fp in files:
        hdr, data_start = read_safetensors_header(fp)
        file_size = fp.stat().st_size
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            if name in seen_names:
                raise ValueError(f"Duplicate tensor key across shards: {name}")
            seen_names.add(name)
            dt = str(meta["dtype"])
            if dt not in _ST_DTYPE_BYTES:
                raise ValueError(f"Unsupported safetensors dtype {dt!r} for tensor {name}")
            shape = [int(d) for d in meta["shape"]]
            off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            if off0 < 0 or off1 < off0 or data_start + off1 > file_size:
                raise ValueError(f"Out-of-bounds data_offsets [{off0}, {off1}] for {name} in {fp}")
            nbytes = off1 - off0
            numel = math.prod(shape) if shape else 1
            expected_bytes = numel * _ST_DTYPE_BYTES[dt]
            if nbytes != expected_bytes:
                raise ValueError(f"Byte mismatch for {name}: header={nbytes} vs expected={expected_bytes}")
            low_name = name.lower()
            is_linear = (
                name.endswith(".weight")
                and len(shape) == 2
                and shape[0] >= 64
                and shape[1] >= 64
                and dt in _FLOAT_DTYPES
                and not any(tok in low_name for tok in _NON_LINEAR_NAME_TOKENS)
            )
            tensors.append({
                "name": name,
                "dtype": dt,
                "shape": shape,
                "numel": numel,
                "nbytes": nbytes,
                "file": str(fp),
                "abs_offset": data_start + off0,
                "is_linear_candidate": is_linear,
            })
            dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
            dtype_bytes[dt] = dtype_bytes.get(dt, 0) + nbytes
            total_params += numel
            total_bytes += nbytes
            if is_linear:
                linear_bytes += nbytes
                linear_params += numel

    if not tensors:
        raise ValueError(f"No tensors found in {source_path}")

    src_dir = p if p.is_dir() else p.parent
    kv_bytes_per_tok, kv_arch = _estimate_kv_bytes_per_token_from_config(src_dir)
    samp_b3, samp_b5 = _sample_lossless_ratios(tensors)

    return {
        "source_path": str(p.resolve()),
        "files": [str(f) for f in files],
        "tensor_count": len(tensors),
        "total_params": total_params,
        "total_bytes": total_bytes,
        "linear_bytes": linear_bytes,
        "linear_params": linear_params,
        "linear_share": (linear_bytes / total_bytes) if total_bytes > 0 else 0.0,
        "dtype_counts": dtype_counts,
        "dtype_bytes": dtype_bytes,
        "kv_bytes_per_token": kv_bytes_per_tok,
        "kv_arch": kv_arch,
        "sampled_lossless_ratio_b3": round(samp_b3, 4) if samp_b3 is not None else None,
        "sampled_lossless_ratio_b5": round(samp_b5, 4) if samp_b5 is not None else None,
        "tensors": tensors,
        "tensor_names": [t["name"] for t in tensors],
    }


def _compute_chunk_rows(rows: int, cols: int, elem_bytes: int, chunk_budget_bytes: int) -> int:
    """Pick row chunk count strictly capped by memory budget (default <= 16 MB raw input)."""
    row_bytes = max(1, cols * elem_bytes)
    max_rows = max(1, chunk_budget_bytes // row_bytes)
    return min(rows, max_rows)


def _iter_raw_chunks(
    tensor_info: dict,
    chunk_budget_bytes: int,
) -> Iterator[Tuple[int, int, int, bytes]]:
    """Stream (row_start, row_count, cols, raw_bytes) directly from disk via seek/read."""
    shape = tensor_info["shape"]
    dt = tensor_info["dtype"]
    elem_bytes = _ST_DTYPE_BYTES[dt]
    if not shape:
        rows, cols = 1, 1
    elif len(shape) == 1:
        rows, cols = 1, shape[0]
    else:
        rows = math.prod(shape[:-1])
        cols = shape[-1]

    if rows == 0 or cols == 0:
        return

    chunk_rows = _compute_chunk_rows(rows, cols, elem_bytes, chunk_budget_bytes)
    row_bytes = cols * elem_bytes
    base_off = int(tensor_info["abs_offset"])
    with Path(tensor_info["file"]).open("rb") as fh:
        for r0 in range(0, rows, chunk_rows):
            nr = min(chunk_rows, rows - r0)
            nbytes = nr * row_bytes
            fh.seek(base_off + r0 * row_bytes)
            buf = fh.read(nbytes)
            if len(buf) != nbytes:
                raise IOError(f"Short read on {tensor_info['name']}: got {len(buf)} of {nbytes}")
            yield r0, nr, cols, buf


# ---------------------------------------------------------------------------
# IEEE-754 Exact Raw-Bit Helpers (BF16 / FP16 / FP32)
# ---------------------------------------------------------------------------

def _bf16_u16_to_float(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u & 0xFFFF) << 16))[0]


def _fp16_u16_to_float(u: int) -> float:
    return struct.unpack("<e", struct.pack("<H", u & 0xFFFF))[0]


def _fp32_u32_to_float(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _raw_bytes_to_uints(raw_bytes: bytes, dt: str) -> List[int]:
    if dt in ("BF16", "F16"):
        a = array.array("H")
        a.frombytes(raw_bytes)
        if sys.byteorder != "little":
            a.byteswap()
        return a.tolist()
    if dt == "F32":
        a = array.array("I")
        a.frombytes(raw_bytes)
        if sys.byteorder != "little":
            a.byteswap()
        return a.tolist()
    raise ValueError(f"Unsupported float dtype: {dt}")


def _uints_to_raw_bytes(vals: List[int], dt: str) -> bytes:
    if dt in ("BF16", "F16"):
        a = array.array("H", (v & 0xFFFF for v in vals))
        if sys.byteorder != "little":
            a.byteswap()
        return a.tobytes()
    if dt == "F32":
        a = array.array("I", (v & 0xFFFFFFFF for v in vals))
        if sys.byteorder != "little":
            a.byteswap()
        return a.tobytes()
    raise ValueError(f"Unsupported float dtype: {dt}")


def _raw_bytes_to_floats(raw_bytes: bytes, dt: str) -> List[float]:
    if dt == "BF16":
        u16 = array.array("H")
        u16.frombytes(raw_bytes)
        if sys.byteorder != "little":
            u16.byteswap()
        # Bulk shift into uint32 -> float32 (10x+ faster than per-element struct.pack/unpack)
        u32 = array.array("I", (u << 16 for u in u16))
        if sys.byteorder != "little":
            u32.byteswap()
        return list(struct.unpack(f"<{len(u32)}f", u32.tobytes()))
    if dt == "F16":
        count = len(raw_bytes) // 2
        return list(struct.unpack(f"<{count}e", raw_bytes))
    if dt == "F32":
        count = len(raw_bytes) // 4
        return list(struct.unpack(f"<{count}f", raw_bytes))
    raise ValueError(f"Unsupported float dtype: {dt}")


_DECOMPOSE_CACHE_16: Dict[str, Dict[int, Tuple[int, int, int, bool, bool, bool]]] = {
    "BF16": {},
    "F16": {},
}


def _decompose_one_raw_ieee(u: int, dt: str) -> Tuple[int, int, int, bool, bool, bool]:
    """Return (signed_odd_mant, min_e, max_e, is_nz_finite, is_special, is_neg_zero)."""
    if dt == "BF16":
        sign = -1 if (u >> 15) else 1
        exp = (u >> 7) & 0xFF
        frac = u & 0x7F
        is_zero = (exp == 0 and frac == 0)
        is_special = (exp == 0xFF)
        is_neg_zero = is_zero and (sign < 0)
        if is_zero or is_special:
            return 0, 0, 0, False, is_special, is_neg_zero
        mant = frac if exp == 0 else (frac | 0x80)
        base_e = -133 if exp == 0 else (exp - 134)
    elif dt == "F16":
        sign = -1 if (u >> 15) else 1
        exp = (u >> 10) & 0x1F
        frac = u & 0x3FF
        is_zero = (exp == 0 and frac == 0)
        is_special = (exp == 0x1F)
        is_neg_zero = is_zero and (sign < 0)
        if is_zero or is_special:
            return 0, 0, 0, False, is_special, is_neg_zero
        mant = frac if exp == 0 else (frac | 0x400)
        base_e = -24 if exp == 0 else (exp - 25)
    elif dt == "F32":
        sign = -1 if (u >> 31) else 1
        exp = (u >> 23) & 0xFF
        frac = u & 0x7FFFFF
        is_zero = (exp == 0 and frac == 0)
        is_special = (exp == 0xFF)
        is_neg_zero = is_zero and (sign < 0)
        if is_zero or is_special:
            return 0, 0, 0, False, is_special, is_neg_zero
        mant = frac if exp == 0 else (frac | 0x800000)
        base_e = -149 if exp == 0 else (exp - 150)
    else:
        raise ValueError(f"Unsupported float dtype: {dt}")

    tz = (mant & -mant).bit_length() - 1
    msb = mant.bit_length() - 1
    mant_odd = (mant >> tz) * sign
    return mant_odd, base_e + tz, base_e + msb, True, False, False


def _reconstruct_one_raw_ieee(val_int: int, shift_e: int, dt: str) -> int:
    """Reconstruct exact raw IEEE-754 integer bits from val_int * 2^(-shift_e)."""
    if val_int == 0:
        return 0
    sign_bit = 1 if val_int < 0 else 0
    mag = -val_int if val_int < 0 else val_int
    tz = (mag & -mag).bit_length() - 1
    mag >>= tz
    e2 = -shift_e + tz
    msb = mag.bit_length() - 1
    top_e = e2 + msb

    if dt == "BF16":
        if top_e < -126:
            # subnormal: value = frac * 2^-133
            sh = e2 - (-133)
            frac = (mag << sh) if sh >= 0 else (mag >> -sh)
            return (sign_bit << 15) | (frac & 0x7F)
        exp_field = top_e + 127
        sh = 7 - msb
        sig = (mag << sh) if sh >= 0 else (mag >> -sh)
        return (sign_bit << 15) | ((exp_field & 0xFF) << 7) | (sig & 0x7F)

    if dt == "F16":
        if top_e < -14:
            sh = e2 - (-24)
            frac = (mag << sh) if sh >= 0 else (mag >> -sh)
            return (sign_bit << 15) | (frac & 0x3FF)
        exp_field = top_e + 15
        sh = 10 - msb
        sig = (mag << sh) if sh >= 0 else (mag >> -sh)
        return (sign_bit << 15) | ((exp_field & 0x1F) << 10) | (sig & 0x3FF)

    if dt == "F32":
        if top_e < -126:
            sh = e2 - (-149)
            frac = (mag << sh) if sh >= 0 else (mag >> -sh)
            return (sign_bit << 31) | (frac & 0x7FFFFF)
        exp_field = top_e + 127
        sh = 23 - msb
        sig = (mag << sh) if sh >= 0 else (mag >> -sh)
        return (sign_bit << 31) | ((exp_field & 0xFF) << 23) | (sig & 0x7FFFFF)

    raise ValueError(f"Unsupported float dtype: {dt}")


# ---------------------------------------------------------------------------
# Bit-Exact Lossless 2-Stream Codec (Base-3 & Base-5, G=16)
# ---------------------------------------------------------------------------

def _encode_balanced_digits_int(val: int, base: int) -> List[int]:
    """LSB-first balanced digits in {-1,0,+1} (base=3) or {-2,-1,0,+1,+2} (base=5)."""
    if val == 0:
        return []
    half = base // 2
    out: List[int] = []
    v = val
    while v != 0:
        r = v % base
        if r > half:
            r -= base
        out.append(r)
        v = (v - r) // base
    return out


_LQS3_DT_CODES: Dict[str, int] = {"BF16": 0, "F16": 1, "F32": 2}
_NATIVE_LQS3_LOADED = False
_NATIVE_LQS3_LIB: Optional[ctypes.CDLL] = None
_NATIVE_LQS3_SOURCE = "python_fallback"


def _bind_lqs3_c_lib(lib: ctypes.CDLL) -> bool:
    if not (hasattr(lib, "studio_cpu_lqs3_encode_chunk") and hasattr(lib, "studio_cpu_lqs3_decode_chunk")):
        return False
    lib.studio_cpu_lqs3_encode_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.studio_cpu_lqs3_encode_chunk.restype = ctypes.c_int
    lib.studio_cpu_lqs3_decode_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.studio_cpu_lqs3_decode_chunk.restype = ctypes.c_int
    return True


def _get_native_lqs3_lib() -> Optional[ctypes.CDLL]:
    """Load prebuilt or temp-cached native C LQS3 lossless codec (never writes into source tree)."""
    global _NATIVE_LQS3_LOADED, _NATIVE_LQS3_LIB, _NATIVE_LQS3_SOURCE
    if _NATIVE_LQS3_LOADED:
        return _NATIVE_LQS3_LIB
    _NATIVE_LQS3_LOADED = True

    here = Path(__file__).resolve().parent
    root = here.parent
    ext = ".dll" if sys.platform == "win32" else ".so"
    lib_names = (f"studio_runtime_cpu{ext}", f"libstudio_runtime_cpu{ext}")

    # 1. Try prebuilt native DLL/SO next to studio_prototype/ or packaged model's native/
    for ndir in (root / "native", here / "native"):
        if not ndir.is_dir():
            continue
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(ndir))
            except OSError:
                pass
        for lname in lib_names:
            cand = ndir / lname
            if cand.is_file():
                try:
                    lib = ctypes.CDLL(str(cand))
                    if _bind_lqs3_c_lib(lib):
                        _NATIVE_LQS3_LIB = lib
                        _NATIVE_LQS3_SOURCE = f"prebuilt:{cand.name}"
                        return lib
                except OSError:
                    pass

    # 2. Auto-compile into system temp cache from native_src/studio_runtime_cpu.c (if gcc/clang available)
    src_c: Optional[Path] = None
    for cand_c in (root / "native_src" / "studio_runtime_cpu.c", root / "native" / "src" / "studio_runtime_cpu.c"):
        if cand_c.is_file():
            src_c = cand_c
            break
    if src_c is None:
        return None

    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None

    try:
        src_hash = hashlib.sha256(src_c.read_bytes()).hexdigest()[:16]
        cache_dir = Path(tempfile.gettempdir()) / "lqs3_native_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        out_lib = cache_dir / f"studio_lqs3_{src_hash}{ext}"
        if not out_lib.is_file():
            tmp_out = cache_dir / f".studio_lqs3_{src_hash}_{os.getpid()}{ext}"
            cmd = [cc, "-O3", "-Wall", "-Wextra", "-Werror", "-shared"]
            if sys.platform != "win32":
                cmd.append("-fPIC")
            else:
                cmd.append("-static")
            cmd.extend([str(src_c), "-o", str(tmp_out), "-lm"])
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and tmp_out.is_file():
                try:
                    os.replace(str(tmp_out), str(out_lib))
                except OSError:
                    if not out_lib.is_file():
                        out_lib = tmp_out
            else:
                if tmp_out.exists():
                    try:
                        tmp_out.unlink()
                    except OSError:
                        pass
                return None

        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(cache_dir))
            except OSError:
                pass
        lib = ctypes.CDLL(str(out_lib))
        if _bind_lqs3_c_lib(lib):
            _NATIVE_LQS3_LIB = lib
            _NATIVE_LQS3_SOURCE = f"temp_cached:{out_lib.name}"
            return lib
    except Exception:
        return None
    return None


def lqs3_native_backend_info() -> dict:
    """Return active LQS3 lossless codec backend status (native C vs pure Python)."""
    lib = _get_native_lqs3_lib()
    return {"native_c_active": lib is not None, "backend": _NATIVE_LQS3_SOURCE}


def _pack_lossless_chunk_c(
    lib: ctypes.CDLL,
    raw_bytes: bytes,
    dt: str,
    base: int,
    group_size: int = DEFAULT_GROUP_SIZE_LOSSLESS,
) -> Tuple[bytes, dict]:
    dt_code = _LQS3_DT_CODES[dt]
    elem_bytes = _ST_DTYPE_BYTES[dt]
    n = len(raw_bytes) // elem_bytes
    num_groups = (n + group_size - 1) // group_size if n > 0 else 0

    raw_buf = (ctypes.c_uint8 * max(1, len(raw_bytes))).from_buffer_copy(raw_bytes) if raw_bytes else (ctypes.c_uint8 * 1)()
    cap = max(4096, len(raw_bytes) * 3 + num_groups * 96 + 1024)
    out_len = ctypes.c_size_t(0)
    stats_arr = (ctypes.c_uint32 * 5)()

    for _ in range(2):
        out_buf = bytearray(cap)
        out_c = (ctypes.c_uint8 * cap).from_buffer(out_buf)
        rc = lib.studio_cpu_lqs3_encode_chunk(
            ctypes.byref(raw_buf),
            ctypes.c_uint32(n),
            ctypes.c_int(dt_code),
            ctypes.c_int(base),
            ctypes.c_int(group_size),
            ctypes.byref(out_c),
            ctypes.c_size_t(cap),
            ctypes.byref(out_len),
            stats_arr,
        )
        del out_c
        if rc == 0:
            actual = int(out_len.value)
            blob = bytes(memoryview(out_buf)[:actual])
            ng = int(stats_arr[0])
            tot_d = int(stats_arr[1])
            return blob, {
                "n_elems": n,
                "num_groups": ng,
                "avg_d": (tot_d / ng) if ng else 0.0,
                "outlier_count": int(stats_arr[2]),
                "neg_zero_count": int(stats_arr[3]),
                "u8_shifts": bool(stats_arr[4]),
                "encoded_bytes": actual,
            }
        if rc == -2 and int(out_len.value) > cap:
            cap = int(out_len.value) + 64
            continue
        raise RuntimeError(f"studio_cpu_lqs3_encode_chunk failed with rc={rc}")
    raise RuntimeError("studio_cpu_lqs3_encode_chunk failed after buffer resize")


def _decode_lossless_chunk_c(lib: ctypes.CDLL, blob: bytes, dt: str) -> bytes:
    dt_code = _LQS3_DT_CODES[dt]
    elem_bytes = _ST_DTYPE_BYTES[dt]
    if len(blob) < 32:
        raise ValueError(f"Truncated LQS3 chunk ({len(blob)} bytes)")
    n_elems = struct.unpack_from("<I", blob, 0)[0]
    req_raw = n_elems * elem_bytes

    in_c = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
    out_buf = bytearray(max(1, req_raw))
    out_c = (ctypes.c_uint8 * len(out_buf)).from_buffer(out_buf)
    out_len = ctypes.c_size_t(0)
    rc = lib.studio_cpu_lqs3_decode_chunk(
        ctypes.byref(in_c),
        ctypes.c_size_t(len(blob)),
        ctypes.c_int(dt_code),
        ctypes.byref(out_c),
        ctypes.c_size_t(len(out_buf)),
        ctypes.byref(out_len),
    )
    del out_c
    if rc != 0:
        raise RuntimeError(f"studio_cpu_lqs3_decode_chunk failed with rc={rc}")
    return bytes(memoryview(out_buf)[: int(out_len.value)])


def _pack_lossless_chunk_py(raw_bytes: bytes, dt: str, base: int, group_size: int = DEFAULT_GROUP_SIZE_LOSSLESS) -> Tuple[bytes, dict]:
    """Pure-Python reference encoder for one chunk of raw IEEE-754 bytes into 2-stream Base-3 or Base-5."""
    uints = _raw_bytes_to_uints(raw_bytes, dt)
    n = len(uints)
    num_groups = (n + group_size - 1) // group_size

    shifts: List[int] = []
    group_d: List[int] = []
    nz_masks = bytearray()
    payload_bits = bytearray()
    bit_buf = 0
    bit_cnt = 0

    outliers: List[Tuple[int, int]] = []   # (flat_idx, raw_uint)
    neg_zeros: List[int] = []              # flat_idx

    def _push_bits(val: int, width: int) -> None:
        nonlocal bit_buf, bit_cnt
        bit_buf |= (val & ((1 << width) - 1)) << bit_cnt
        bit_cnt += width
        while bit_cnt >= 8:
            payload_bits.append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_cnt -= 8

    # Base-3 non-zero digit: {-1 -> 0, +1 -> 1} (1 bit)
    # Base-5 non-zero digit: {-2 -> 0, -1 -> 1, +1 -> 2, +2 -> 3} (2 bits)
    nz_width = 1 if base == 3 else 2
    b5_code = {-2: 0, -1: 1, 1: 2, 2: 3}

    total_d = 0
    cache16 = _DECOMPOSE_CACHE_16.get(dt)
    for g in range(num_groups):
        g0 = g * group_size
        g1 = min(n, g0 + group_size)
        g_len = g1 - g0

        if cache16 is not None:
            decomposed = []
            for k in range(g_len):
                uk = uints[g0 + k]
                entry = cache16.get(uk)
                if entry is None:
                    entry = _decompose_one_raw_ieee(uk, dt)
                    cache16[uk] = entry
                decomposed.append(entry)
        else:
            decomposed = [_decompose_one_raw_ieee(uints[g0 + k], dt) for k in range(g_len)]
        nz_lanes = [(k, d) for k, d in enumerate(decomposed) if d[3]]
        for k, d in enumerate(decomposed):
            if d[4]:  # NaN / Inf -> outlier side-table
                outliers.append((g0 + k, uints[g0 + k]))
            elif d[5]:  # -0.0 -> explicit sign preservation
                neg_zeros.append(g0 + k)

        if not nz_lanes:
            shifts.append(0)
            group_d.append(0)
            continue

        g_max_e = max(d[2] for _, d in nz_lanes)
        min_dense_e = g_max_e - (MAX_EXACT_BITS - 1)
        dense_min_e: Optional[int] = None
        for k, d in nz_lanes:
            if d[1] < min_dense_e:
                outliers.append((g0 + k, uints[g0 + k]))
            else:
                dense_min_e = d[1] if dense_min_e is None else min(dense_min_e, d[1])

        if dense_min_e is None:
            shifts.append(0)
            group_d.append(0)
            continue

        shift_e = -dense_min_e
        shifts.append(shift_e)

        lane_digits: List[List[int]] = []
        d_max = 0
        for k, d in enumerate(decomposed):
            if not d[3] or d[1] < min_dense_e:
                lane_digits.append([])
                continue
            aligned_int = d[0] << (d[1] + shift_e)
            digs = _encode_balanced_digits_int(aligned_int, base)
            if len(digs) > d_max:
                d_max = len(digs)
            lane_digits.append(digs)

        group_d.append(d_max)
        total_d += d_max
        # Pack MSB -> LSB planes for progressive-compatible layout
        for p in range(d_max - 1, -1, -1):
            mask = 0
            for k in range(g_len):
                dig = lane_digits[k][p] if p < len(lane_digits[k]) else 0
                if dig != 0:
                    mask |= (1 << k)
                    code = (1 if dig > 0 else 0) if base == 3 else b5_code[dig]
                    _push_bits(code, nz_width)
            nz_masks.extend(struct.pack("<H", mask))

    if bit_cnt > 0:
        payload_bits.append(bit_buf & 0xFF)

    # Compact shift encoding: uint8 if all in [0..255], else int16
    use_u8_shift = all(0 <= s <= 255 for s in shifts)
    shift_fmt = "B" if use_u8_shift else "h"
    shift_bytes = struct.pack(f"<{len(shifts)}{shift_fmt}", *shifts) if shifts else b""
    gd_bytes = bytes(group_d)

    # Side-tables
    val_fmt = "H" if dt in ("BF16", "F16") else "I"
    out_bytes = b"".join(struct.pack(f"<I{val_fmt}", idx, val) for idx, val in outliers)
    nz_zero_bytes = struct.pack(f"<{len(neg_zeros)}I", *neg_zeros) if neg_zeros else b""

    # Chunk wire format:
    # <IBBBBIIIII : n_elems, shift_code(0=u8,1=i16), base, group_size, reserved,
    #               len(shift_bytes), len(gd_bytes), len(nz_masks), len(payload_bits),
    #               len(outliers), len(neg_zeros)
    header = struct.pack(
        "<IBBBBIIIIII",
        n,
        0 if use_u8_shift else 1,
        base,
        group_size,
        0,
        len(shift_bytes),
        len(gd_bytes),
        len(nz_masks),
        len(payload_bits),
        len(outliers),
        len(neg_zeros),
    )
    blob = header + shift_bytes + gd_bytes + bytes(nz_masks) + bytes(payload_bits) + out_bytes + nz_zero_bytes
    stats = {
        "n_elems": n,
        "num_groups": num_groups,
        "avg_d": (total_d / num_groups) if num_groups else 0.0,
        "outlier_count": len(outliers),
        "neg_zero_count": len(neg_zeros),
        "u8_shifts": use_u8_shift,
        "encoded_bytes": len(blob),
    }
    return blob, stats


def _pack_lossless_chunk(raw_bytes: bytes, dt: str, base: int, group_size: int = DEFAULT_GROUP_SIZE_LOSSLESS) -> Tuple[bytes, dict]:
    """Encode one chunk of raw IEEE-754 bytes losslessly into 2-stream Base-3 or Base-5 (native C when available)."""
    lib = _get_native_lqs3_lib()
    if lib is not None and dt in _LQS3_DT_CODES and 1 <= group_size <= 16 and base in (3, 5):
        return _pack_lossless_chunk_c(lib, raw_bytes, dt, base=base, group_size=group_size)
    return _pack_lossless_chunk_py(raw_bytes, dt, base=base, group_size=group_size)


def _decode_lossless_chunk_py(blob: bytes, dt: str) -> bytes:
    """Pure-Python reference decoder for one LQS3 lossless chunk back to exact raw IEEE-754 bytes."""
    hdr_sz = struct.calcsize("<IBBBBIIIIII")
    (
        n,
        shift_code,
        base,
        group_size,
        _res,
        len_shift,
        len_gd,
        len_masks,
        len_payload,
        n_outliers,
        n_neg_zeros,
    ) = struct.unpack("<IBBBBIIIIII", blob[:hdr_sz])

    pos = hdr_sz
    shift_bytes = blob[pos : pos + len_shift]
    pos += len_shift
    gd_bytes = blob[pos : pos + len_gd]
    pos += len_gd
    nz_masks = blob[pos : pos + len_masks]
    pos += len_masks
    payload = blob[pos : pos + len_payload]
    pos += len_payload

    val_fmt = "H" if dt in ("BF16", "F16") else "I"
    out_rec_sz = struct.calcsize(f"<I{val_fmt}")
    out_bytes = blob[pos : pos + n_outliers * out_rec_sz]
    pos += n_outliers * out_rec_sz
    nz_zero_bytes = blob[pos : pos + n_neg_zeros * 4]

    num_groups = len_gd
    shift_fmt = "B" if shift_code == 0 else "h"
    shifts = list(struct.unpack(f"<{num_groups}{shift_fmt}", shift_bytes)) if num_groups else []

    nz_width = 1 if base == 3 else 2
    nz_mask_bits = (1 << nz_width) - 1
    b5_dec = (-2, -1, 1, 2)
    b3_dec = (-1, 1)

    bit_pos = 0

    def _pop_bits() -> int:
        nonlocal bit_pos
        byte_i = bit_pos >> 3
        bit_off = bit_pos & 7
        val = payload[byte_i] >> bit_off
        if bit_off + nz_width > 8 and byte_i + 1 < len(payload):
            val |= payload[byte_i + 1] << (8 - bit_off)
        bit_pos += nz_width
        return val & nz_mask_bits

    out_uints = [0] * n
    mask_pos = 0
    for g in range(num_groups):
        d_max = gd_bytes[g]
        if d_max == 0:
            continue
        g0 = g * group_size
        g1 = min(n, g0 + group_size)
        g_len = g1 - g0
        accs = [0] * g_len
        for _ in range(d_max):
            mask = struct.unpack_from("<H", nz_masks, mask_pos)[0]
            mask_pos += 2
            for k in range(g_len):
                acc = accs[k] * base
                if (mask >> k) & 1:
                    code = _pop_bits()
                    acc += b3_dec[code] if base == 3 else b5_dec[code]
                accs[k] = acc
        sh = shifts[g]
        for k in range(g_len):
            if accs[k] != 0:
                out_uints[g0 + k] = _reconstruct_one_raw_ieee(accs[k], sh, dt)

    # Restore exact outliers and -0.0 sign bits
    for i in range(n_outliers):
        idx, val = struct.unpack_from(f"<I{val_fmt}", out_bytes, i * out_rec_sz)
        out_uints[idx] = val

    neg_zero_raw = 0x8000 if dt in ("BF16", "F16") else 0x80000000
    for i in range(n_neg_zeros):
        idx = struct.unpack_from("<I", nz_zero_bytes, i * 4)[0]
        out_uints[idx] = neg_zero_raw

    return _uints_to_raw_bytes(out_uints, dt)


def decode_lossless_chunk(blob: bytes, dt: str) -> bytes:
    """Decode one LQS3 lossless chunk back to exact raw IEEE-754 bytes (native C when available)."""
    lib = _get_native_lqs3_lib()
    if lib is not None and dt in _LQS3_DT_CODES:
        return _decode_lossless_chunk_c(lib, blob, dt)
    return _decode_lossless_chunk_py(blob, dt)


# ---------------------------------------------------------------------------
# Fast Packed Runtime Codec (LQP1: Balanced Base-3 2-bit / Base-5 Nibble-4b, G=128)
# ---------------------------------------------------------------------------

def _pack_fast_runtime_chunk_numpy(
    raw_bytes: bytes,
    dt: str,
    rows: int,
    cols: int,
    base: int,
    digits: int,
    group_size: int,
) -> Tuple[bytes, float, float]:
    """Vectorized NumPy fast path (50x-200x faster than Python loops, strictly chunk-bounded RAM)."""
    assert np is not None
    if dt == "BF16":
        u16 = np.frombuffer(raw_bytes, dtype="<u2")
        w = (u16.astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)
    elif dt == "F16":
        w = np.frombuffer(raw_bytes, dtype="<f2").astype(np.float32).reshape(rows, cols)
    elif dt == "F32":
        w = np.frombuffer(raw_bytes, dtype="<f4").reshape(rows, cols)
    else:
        raise ValueError(f"Unsupported float dtype: {dt}")

    # Replace NaN/Inf with 0.0 cleanly (matches scalar path)
    w_clean = np.where(np.isfinite(w), w, np.float32(0.0))

    max_q = (base ** digits - 1) // 2
    half = base // 2
    gpr = (cols + group_size - 1) // group_size
    k_pad = gpr * group_size

    if k_pad != cols:
        w_pad = np.zeros((rows, k_pad), dtype=np.float32)
        w_pad[:, :cols] = w_clean
    else:
        w_pad = w_clean

    wg = w_pad.reshape(rows, gpr, group_size)
    amax = np.max(np.abs(wg), axis=2)  # (rows, gpr)
    scales = np.where(amax > 0.0, amax / np.float32(max_q), np.float32(0.0)).astype("<f4")
    inv_scales = np.where(scales > 0.0, np.float32(1.0) / scales, np.float32(0.0))

    q = np.rint(wg * inv_scales[:, :, None]).astype(np.int32)
    np.clip(q, -max_q, max_q, out=q)

    # Measure exact L2 error on real (unpadded) columns
    w_hat = (q.astype(np.float32) * scales[:, :, None]).reshape(rows, k_pad)[:, :cols]
    diff = (w_clean - w_hat).astype(np.float64)
    sum_sq_err = float(np.sum(diff * diff))
    sum_sq_ref = float(np.sum(w_clean.astype(np.float64) ** 2))

    q_flat = q.reshape(rows, k_pad)
    elems_per_byte = 4 if base == 3 else 2
    plane_row_bytes = k_pad // elems_per_byte
    packed = np.empty((rows, digits, plane_row_bytes), dtype=np.uint8)

    rem = q_flat.copy()
    for d_lsb in range(digits):
        rem_mod = np.remainder(rem, base)
        rem_mod = np.where(rem_mod > half, rem_mod - base, rem_mod)
        rem = (rem - rem_mod) // base
        d_msb = (digits - 1) - d_lsb
        if base == 3:
            codes = np.where(rem_mod == 0, 0, np.where(rem_mod > 0, 1, 2)).astype(np.uint8)
            c4 = codes.reshape(rows, plane_row_bytes, 4)
            packed[:, d_msb, :] = c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)
        else:
            codes = (rem_mod + 2).astype(np.uint8)  # 0..4, neutral zero = 2 -> 0x22 in padding!
            c2 = codes.reshape(rows, plane_row_bytes, 2)
            packed[:, d_msb, :] = c2[:, :, 0] | (c2[:, :, 1] << 4)

    hdr = struct.pack("<IIIIII", rows, cols, k_pad, gpr, base, digits)
    return hdr + scales.tobytes() + packed.tobytes(), sum_sq_err, sum_sq_ref


def _pack_fast_runtime_chunk(
    raw_bytes: bytes,
    dt: str,
    rows: int,
    cols: int,
    base: int,
    digits: int,
    group_size: int = DEFAULT_GROUP_SIZE_PACKED,
) -> Tuple[bytes, float, float]:
    """Quantize and pack a 2D chunk into MSB-first Base-3 (2-bit) or Base-5 (4-bit) G=128 runtime layout.

    Returns (encoded_blob, sum_sq_err, sum_sq_ref).
    Exact math matches native_src/studio_runtime_cpu.c & studio_runtime_cuda.cu:
      max_q = (base**digits - 1) // 2
      scale_g = max(|w_g|) / max_q
      w_hat = q_int * scale_g, where q_int = sum_{d=0..D-1} digit_d * base^d
    """
    if HAS_NUMPY and np is not None:
        return _pack_fast_runtime_chunk_numpy(raw_bytes, dt, rows, cols, base, digits, group_size)

    floats = _raw_bytes_to_floats(raw_bytes, dt)
    max_q = (base ** digits - 1) // 2
    half = base // 2
    gpr = (cols + group_size - 1) // group_size
    k_pad = gpr * group_size

    scales = array.array("f", [0.0] * (rows * gpr))
    # Packing per digit plane:
    # Base-3: 4 trits/byte (2 bits each: 0->0, +1->1, -1->2); neutral zero byte = 0x00
    # Base-5: 2 digits/byte (4 bits each: stored as digit + 2 in [0..4]); neutral zero byte = 0x22!
    elems_per_byte = 4 if base == 3 else 2
    plane_row_bytes = (k_pad + elems_per_byte - 1) // elems_per_byte
    init_byte = 0x00 if base == 3 else 0x22
    packed_planes = bytearray([init_byte]) * (rows * digits * plane_row_bytes)

    sum_sq_err = 0.0
    sum_sq_ref = 0.0
    isfinite = math.isfinite

    for r in range(rows):
        row_off = r * cols
        r_digits_base = r * digits
        for g in range(gpr):
            c0 = g * group_size
            c1 = min(cols, c0 + group_size)
            amax = 0.0
            for c in range(c0, c1):
                v = floats[row_off + c]
                if isfinite(v):
                    av = -v if v < 0.0 else v
                    if av > amax:
                        amax = av
            scale = (amax / max_q) if amax > 0.0 else 0.0
            inv_scale = (1.0 / scale) if scale > 0.0 else 0.0
            scales[r * gpr + g] = scale

            for c in range(c0, c1):
                v = floats[row_off + c]
                if not isfinite(v):
                    v = 0.0
                q = int(round(v * inv_scale)) if inv_scale > 0.0 else 0
                if q > max_q:
                    q = max_q
                elif q < -max_q:
                    q = -max_q
                diff = v - (q * scale)
                sum_sq_err += diff * diff
                sum_sq_ref += v * v

                # Decompose q into D balanced digits (LSB -> MSB), write MSB-first into planes
                rem = q
                if base == 3:
                    byte_idx = c >> 2
                    shift_bits = (c & 3) * 2
                    for d_lsb in range(digits):
                        rem_mod = rem % 3
                        if rem_mod > 1:
                            rem_mod -= 3
                        rem = (rem - rem_mod) // 3
                        if rem_mod != 0:
                            code = 1 if rem_mod > 0 else 2
                            plane_base = (r_digits_base + (digits - 1 - d_lsb)) * plane_row_bytes
                            packed_planes[plane_base + byte_idx] |= (code << shift_bits)
                else:
                    byte_idx = c >> 1
                    is_hi = c & 1
                    for d_lsb in range(digits):
                        rem_mod = rem % 5
                        if rem_mod > half:
                            rem_mod -= 5
                        rem = (rem - rem_mod) // 5
                        if rem_mod != 0:
                            code = rem_mod + 2  # 0..4 (overwrite neutral 0x2 nibble)
                            pos = (r_digits_base + (digits - 1 - d_lsb)) * plane_row_bytes + byte_idx
                            if is_hi:
                                packed_planes[pos] = (packed_planes[pos] & 0x0F) | (code << 4)
                            else:
                                packed_planes[pos] = (packed_planes[pos] & 0xF0) | code

    if sys.byteorder != "little":
        scales.byteswap()
    scale_bytes = scales.tobytes()
    hdr = struct.pack("<IIIIII", rows, cols, k_pad, gpr, base, digits)
    return hdr + scale_bytes + bytes(packed_planes), sum_sq_err, sum_sq_ref


# ---------------------------------------------------------------------------
# Streaming File Converter (<= 1 GB RAM Budget + Read-Back Verification)
# ---------------------------------------------------------------------------

def convert_model_streaming(
    source_path: str | Path,
    output_file: str | Path,
    base: int = 5,
    precision_idx: int = 4,
    ram_budget_mb: int = DEFAULT_RAM_BUDGET_MB,
    tensor_filter: Optional[List[str]] = None,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """Stream-convert a .safetensors model under a strict <= 1 GB peak RAM budget.

    - Writes exclusively to a unique temp file in output_file.parent and atomically replaces
      output_file ONLY after verification succeeds (on cancel/error, temp file is deleted).
    - Refuses writing inside or onto source_path (strict read-only source invariant).
    - When precision_idx == 4 (Lossless Exact), reads EVERY chunk back from disk and asserts
      raw_bits_mismatch == 0 before publishing.
    """
    if base not in (3, 5):
        raise ValueError(f"Unsupported base {base}; expected 3 or 5.")
    if not (0 <= precision_idx < len(SLIDER_STOPS)):
        raise ValueError(f"precision_idx {precision_idx} out of range 0..{len(SLIDER_STOPS)-1}")

    src = Path(source_path)
    out = Path(output_file)
    if is_inside_or_equal(out, src):
        raise ValueError(f"Read-only guard: output path {out} cannot be inside or equal to source {src}")
    if out.exists() and out.is_dir():
        raise ValueError(f"Output path is an existing directory: {out}")

    stop = SLIDER_STOPS[precision_idx]
    is_lossless = bool(stop["is_lossless"])
    digits = None if is_lossless else int(stop["digits_b3"] if base == 3 else stop["digits_b5"])
    group_size = int(stop["group_size"])

    # Keep raw chunk working memory strictly tiny relative to RAM budget
    # (<= 8 MB raw bytes/chunk leaves huge headroom well below 1 GB RSS!)
    chunk_budget_bytes = max(1 * 1024 * 1024, min(8 * 1024 * 1024, (ram_budget_mb * 1024 * 1024) // 64))

    scan = quick_scan_safetensors(src)
    filter_set = set(tensor_filter) if tensor_filter else None
    selected = [t for t in scan["tensors"] if filter_set is None or t["name"] in filter_set]
    if not selected:
        raise ValueError("No matching tensors found to convert.")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{out.stem}.", suffix=".tmp", dir=str(out.parent))
    tmp_path = Path(tmp_name)

    t0 = time.perf_counter()
    total_src_bytes = sum(t["nbytes"] for t in selected)
    done_src_bytes = 0
    total_outliers = 0
    total_neg_zeros = 0
    raw_bits_mismatch = 0
    sum_sq_err = 0.0
    sum_sq_ref = 0.0
    peak_rss_seen = 0.0

    manifest_tensors: List[dict] = []

    def _check_cancel_and_ram() -> Tuple[float, float]:
        nonlocal peak_rss_seen
        if cancel_event is not None and cancel_event.is_set():
            raise ConversionCancelled("Conversion cancelled by user.")
        cur_mb, pk_mb = get_process_rss_mb()
        if pk_mb > peak_rss_seen:
            peak_rss_seen = pk_mb
        if ram_budget_mb > 0 and cur_mb > ram_budget_mb:
            raise RamBudgetExceeded(
                f"Live RSS {cur_mb:.1f} MB exceeded configured {ram_budget_mb} MB hard cap."
            )
        return cur_mb, pk_mb

    try:
        with os.fdopen(tmp_fd, "wb") as out_f:
            magic = LQS_MAGIC_V3 if is_lossless else LQP_MAGIC_V1
            footer_magic = LQS_FOOTER_V3 if is_lossless else LQP_FOOTER_V1
            out_f.write(magic)

            for t_idx, tinfo in enumerate(selected):
                _check_cancel_and_ram()
                name = tinfo["name"]
                dt = tinfo["dtype"]
                shape = tinfo["shape"]
                nbytes = tinfo["nbytes"]

                is_float = dt in _FLOAT_DTYPES
                is_packable_linear = (not is_lossless) and bool(tinfo["is_linear_candidate"])

                t_entry: dict = {
                    "name": name,
                    "dtype": dt,
                    "shape": shape,
                    "orig_bytes": nbytes,
                    "encoding": "raw_passthrough",
                    "chunks": [],
                }

                if not is_float or (not is_lossless and not is_packable_linear):
                    # Stream raw passthrough (non-float metadata or non-linear embeddings/norms in packed mode)
                    t_entry["encoding"] = "raw_passthrough"
                    off = out_f.tell()
                    with Path(tinfo["file"]).open("rb") as fh:
                        fh.seek(tinfo["abs_offset"])
                        rem = nbytes
                        while rem > 0:
                            _check_cancel_and_ram()
                            piece = fh.read(min(chunk_budget_bytes, rem))
                            if not piece:
                                raise IOError(f"Short read during passthrough of {name}")
                            out_f.write(piece)
                            rem -= len(piece)
                            done_src_bytes += len(piece)
                    t_entry["chunks"].append({"offset": off, "length": nbytes, "row_start": 0, "rows": shape[0] if shape else 1})
                elif is_lossless:
                    t_entry["encoding"] = f"lqs3_b{base}_g{group_size}"
                    for r0, nr, cols, raw_chunk in _iter_raw_chunks(tinfo, chunk_budget_bytes):
                        _check_cancel_and_ram()
                        blob, st = _pack_lossless_chunk(raw_chunk, dt, base=base, group_size=group_size)
                        off = out_f.tell()
                        out_f.write(blob)
                        t_entry["chunks"].append({
                            "offset": off,
                            "length": len(blob),
                            "row_start": r0,
                            "rows": nr,
                            "cols": cols,
                            "avg_d": round(st["avg_d"], 3),
                        })
                        total_outliers += st["outlier_count"]
                        total_neg_zeros += st["neg_zero_count"]
                        done_src_bytes += len(raw_chunk)
                        del raw_chunk, blob
                    gc.collect()
                else:
                    assert digits is not None
                    t_entry["encoding"] = f"lqp1_b{base}_d{digits}_g{group_size}"
                    for r0, nr, cols, raw_chunk in _iter_raw_chunks(tinfo, chunk_budget_bytes):
                        _check_cancel_and_ram()
                        blob, sq_e, sq_r = _pack_fast_runtime_chunk(
                            raw_chunk, dt, nr, cols, base=base, digits=digits, group_size=group_size
                        )
                        off = out_f.tell()
                        out_f.write(blob)
                        t_entry["chunks"].append({
                            "offset": off,
                            "length": len(blob),
                            "row_start": r0,
                            "rows": nr,
                            "cols": cols,
                        })
                        sum_sq_err += sq_e
                        sum_sq_ref += sq_r
                        done_src_bytes += len(raw_chunk)
                        del raw_chunk, blob
                    gc.collect()

                manifest_tensors.append(t_entry)
                if progress_cb is not None:
                    frac = (done_src_bytes / total_src_bytes) if total_src_bytes > 0 else 1.0
                    cur_mb, pk_mb = _check_cancel_and_ram()
                    progress_cb(
                        f"[{t_idx+1}/{len(selected)}] {name} ({t_entry['encoding']}) | RSS={cur_mb:.1f} MB (peak {pk_mb:.1f} MB)",
                        min(0.85, frac * 0.85),
                    )

            rel_l2 = 0.0 if is_lossless else (math.sqrt(sum_sq_err / sum_sq_ref) if sum_sq_ref > 0.0 else 0.0)
            manifest = {
                "format": "LQSP3_LOSSLESS" if is_lossless else "LQPP1_PACKED",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "base": base,
                "precision_idx": precision_idx,
                "precision_id": stop["id"],
                "precision_label": stop["label"],
                "is_lossless": is_lossless,
                "digits": digits,
                "group_size": group_size,
                "total_orig_bytes": total_src_bytes,
                "tensor_count": len(manifest_tensors),
                "outlier_count": total_outliers,
                "neg_zero_count": total_neg_zeros,
                "measured_rel_l2": rel_l2,
                "tensors": manifest_tensors,
            }
            manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
            manifest_offset = out_f.tell()
            out_f.write(manifest_bytes)
            out_f.write(struct.pack("<QQ8s", manifest_offset, len(manifest_bytes), footer_magic))
            out_f.flush()
            os.fsync(out_f.fileno())

        # Disk Read-Back Verification BEFORE Atomic Publication
        if is_lossless:
            if progress_cb is not None:
                progress_cb("Verifying bit-exact disk read-back (raw_bits_mismatch == 0)...", 0.88)
            with tmp_path.open("rb") as vf:
                for tinfo, t_entry in zip(selected, manifest_tensors):
                    _check_cancel_and_ram()
                    dt = tinfo["dtype"]
                    if t_entry["encoding"] == "raw_passthrough":
                        ch = t_entry["chunks"][0]
                        vf.seek(ch["offset"])
                        got = vf.read(ch["length"])
                        with Path(tinfo["file"]).open("rb") as sf:
                            sf.seek(tinfo["abs_offset"])
                            exp = sf.read(tinfo["nbytes"])
                        if got != exp:
                            raw_bits_mismatch += sum(1 for a, b in zip(got, exp) if a != b) + abs(len(got) - len(exp))
                    else:
                        chunks_iter = _iter_raw_chunks(tinfo, chunk_budget_bytes)
                        for ch, (_r0, _nr, _cols, orig_raw) in zip(t_entry["chunks"], chunks_iter):
                            _check_cancel_and_ram()
                            vf.seek(ch["offset"])
                            enc_blob = vf.read(ch["length"])
                            dec_raw = decode_lossless_chunk(enc_blob, dt)
                            if dec_raw != orig_raw:
                                step = _ST_DTYPE_BYTES[dt]
                                for bi in range(0, min(len(dec_raw), len(orig_raw)), step):
                                    if dec_raw[bi : bi + step] != orig_raw[bi : bi + step]:
                                        raw_bits_mismatch += 1
            if raw_bits_mismatch != 0:
                raise RuntimeError(f"Disk read-back verification FAILED: raw_bits_mismatch={raw_bits_mismatch}")

        os.replace(str(tmp_path), str(out))
        tmp_path = None  # type: ignore[assignment]

        elapsed_s = time.perf_counter() - t0
        out_bytes = out.stat().st_size
        out_sha = sha256_file(out)
        cur_mb, pk_mb = get_process_rss_mb()
        peak_rss_seen = max(peak_rss_seen, pk_mb)

        if progress_cb is not None:
            progress_cb(
                f"DONE: {out.name} ({out_bytes/1e6:.2f} MB, ratio {out_bytes/max(1,total_src_bytes):.4f}x, "
                f"peak RSS={peak_rss_seen:.1f} MB, mismatch={raw_bits_mismatch})",
                1.0,
            )

        return {
            "status": "PASS",
            "format": "LQSP3_LOSSLESS" if is_lossless else "LQPP1_PACKED",
            "source_path": str(src.resolve()),
            "output_file": str(out.resolve()),
            "output_sha256": out_sha,
            "base": base,
            "precision_idx": precision_idx,
            "precision_id": stop["id"],
            "precision_label": stop["label"],
            "is_lossless": is_lossless,
            "digits": digits,
            "group_size": group_size,
            "tensor_count": len(manifest_tensors),
            "orig_bytes": total_src_bytes,
            "output_bytes": out_bytes,
            "ratio_vs_orig": out_bytes / max(1, total_src_bytes),
            "raw_bits_mismatch": raw_bits_mismatch if is_lossless else None,
            "measured_rel_l2": 0.0 if is_lossless else (math.sqrt(sum_sq_err / sum_sq_ref) if sum_sq_ref > 0.0 else 0.0),
            "outlier_count": total_outliers,
            "neg_zero_count": total_neg_zeros,
            "ram_budget_mb": ram_budget_mb,
            "peak_rss_mb": round(peak_rss_seen, 2),
            "peak_rss_under_cap": (peak_rss_seen <= ram_budget_mb) if ram_budget_mb > 0 else True,
            "elapsed_sec": round(elapsed_s, 3),
            "numpy_accelerated": HAS_NUMPY,
            "lqs3_native_c_accelerated": bool(is_lossless and lqs3_native_backend_info()["native_c_active"]),
        }
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
