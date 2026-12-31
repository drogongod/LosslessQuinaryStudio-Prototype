"""
runtime_loader.py — Live .lqp/.lqs Archive Reader, Native DLL Dispatcher & Growable Causal LM Runtime.
License: PolyForm Noncommercial License 1.0.0

Capabilities:
  1. StudioArchiveReader (pure Python stdlib, zero optional deps):
     - Reads LQPP1 (.lqp) and LQSP3 (.lqs) footer manifests via O(1) seek.
     - Streams raw passthrough tensors, bit-exact .lqs tensors (via decode_lossless_chunk),
       and chunk-reassembled packed Base-3/Base-5 G=128 tensors.
     - verify_archive_matvec_on_disk() proves real .lqp tensors read directly from disk
       match an exact Python dequantization oracle through studio_runtime_cpu.{dll|so}.

  2. StudioPackedLinear & StudioLiveModel (lazy-imported PyTorch + Transformers):
     - Loads converted HuggingFace models directly from .lqp or .lqs without needing the
       original .safetensors files and with ZERO persistent BF16/FP32 weight copy for packed
       linear layers.
     - Runs native studio_runtime_cuda / studio_runtime_cpu G=128 kernels on decode (seq==1)
       with CUDA stream forwarding (100% compatible with torch.inference_mode() + CUDA Graphs).
     - First-class PARAMETER GROWTH: every StudioPackedLinear layer supports live dynamic
       attachment of stackable zero-initialized LoRA shards AND physical SiLU hidden-neuron
       expansion banks, anti-forgetting shard freezing, live online AdamW learning strictly
       on unfrozen grown parameters, and episodic-memory-to-parameter consolidation!

WORK IN PROGRESS - KNOWN GAP (measured 2026-12-30, see FINDINGS.md):
  Lossless .lqs copies are exact on disk but do NOT run in base 3 or 5. Loading one turns every
  weight into an ordinary 32-bit float (0 of 56 layers packed; 256 MB in memory for a 128 MB F16
  model). Only the packed .lqp settings (D=1..4) run packed. The intended fix is a lossless
  running path that computes straight from the exact digits with Egyptian math (table, doubling,
  add, subtract). Do not "fix" this by unpacking to a different float format.
"""
from __future__ import annotations

import array
import ctypes
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Support importing either inside studio_prototype/ (engine.*) or standalone packaged model (runtime.*)
try:
    from engine.low_ram_codec import (  # type: ignore
        LQP_FOOTER_V1,
        LQP_MAGIC_V1,
        LQS_FOOTER_V3,
        LQS_MAGIC_V3,
        decode_lossless_chunk,
    )
    from engine.continual_memory import ContinualMemoryBridge, ParameterGrowthBank, verify_seed_integrity  # type: ignore
except ImportError:
    from low_ram_codec import (  # type: ignore
        LQP_FOOTER_V1,
        LQP_MAGIC_V1,
        LQS_FOOTER_V3,
        LQS_MAGIC_V3,
        decode_lossless_chunk,
    )
    from continual_memory import ContinualMemoryBridge, ParameterGrowthBank, verify_seed_integrity  # type: ignore


# ===========================================================================
# 1. Native DLL/SO Loaders (with Claude's Windows MinGW -static diagnostic)
# ===========================================================================

def load_native_cpu_lib(native_dir: str | Path) -> Tuple[Optional[ctypes.CDLL], Optional[Path], str]:
    ndir = Path(native_dir)
    ext = ".dll" if sys.platform == "win32" else ".so"
    candidates = [
        ndir / f"studio_runtime_cpu{ext}",
        ndir / f"libstudio_runtime_cpu{ext}",
    ]
    if sys.platform == "win32" and hasattr(os, "add_dll_directory") and ndir.is_dir():
        try:
            os.add_dll_directory(str(ndir))
        except OSError:
            pass
    for p in candidates:
        if p.is_file():
            try:
                lib = ctypes.CDLL(str(p))
                _bind_cpu_signatures(lib)
                return lib, p, f"Loaded {p.name}"
            except OSError as exc:
                msg = (
                    f"Found {p.name} but it failed to load ({exc}). "
                    "On Windows this usually means MinGW runtime DLLs (libgomp-1.dll, "
                    "libgcc_s_seh-1.dll, libwinpthread-1.dll) are missing — rebuild with "
                    "-static via native\\build_native.bat."
                )
                return None, p, msg
    return None, None, "No compiled CPU native library found in native/. Run native/build_native.bat or build_native.sh."


def _bind_cpu_signatures(lib: ctypes.CDLL) -> None:
    lib.studio_cpu_abi_version.argtypes = []
    lib.studio_cpu_abi_version.restype = ctypes.c_int
    for fn_name in ("studio_cpu_matvec_b5_g128", "studio_cpu_matvec_b3_g128"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        fn.restype = ctypes.c_int


def load_native_cuda_lib(native_dir: str | Path) -> Tuple[Optional[ctypes.CDLL], Optional[Path], str]:
    ndir = Path(native_dir)
    ext = ".dll" if sys.platform == "win32" else ".so"
    candidates = [
        ndir / f"studio_runtime_cuda{ext}",
        ndir / f"libstudio_runtime_cuda{ext}",
    ]
    if sys.platform == "win32" and hasattr(os, "add_dll_directory") and ndir.is_dir():
        try:
            os.add_dll_directory(str(ndir))
        except OSError:
            pass
    for p in candidates:
        if p.is_file():
            try:
                lib = ctypes.CDLL(str(p))
                lib.studio_cuda_abi_version.argtypes = []
                lib.studio_cuda_abi_version.restype = ctypes.c_int
                for fn_name in ("studio_cuda_matvec_b5_g128", "studio_cuda_matvec_b3_g128"):
                    fn = getattr(lib, fn_name)
                    fn.argtypes = [
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_void_p,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_int,
                        ctypes.c_void_p,
                    ]
                    fn.restype = ctypes.c_int
                return lib, p, f"Loaded {p.name}"
            except OSError as exc:
                return None, p, f"Found {p.name} but failed to load ({exc})."
    return None, None, "No compiled CUDA native library found in native/."


# ===========================================================================
# 2. StudioArchiveReader — Pure-Stdlib .lqp / .lqs Reader & Disk Oracle
# ===========================================================================

class StudioArchiveReader:
    """Seek-based reader for LQPP1 (.lqp) and LQSP3 (.lqs) Studio weight archives."""

    def __init__(self, archive_path: str | Path) -> None:
        self.path = Path(archive_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Weights archive not found: {self.path}")
        self.manifest = self._read_footer_manifest()
        self.tensors_by_name: Dict[str, dict] = {t["name"]: t for t in self.manifest.get("tensors", [])}

    def _read_footer_manifest(self) -> dict:
        size = self.path.stat().st_size
        if size < 32:
            raise ValueError(f"Archive too small ({size} bytes): {self.path}")
        with self.path.open("rb") as fh:
            magic = fh.read(8)
            if magic not in (LQP_MAGIC_V1, LQS_MAGIC_V3):
                raise ValueError(f"Unrecognized Studio archive magic {magic!r} in {self.path}")
            fh.seek(size - 24)
            tail = fh.read(24)
            manifest_offset, manifest_len, footer = struct.unpack("<QQ8s", tail)
            expected_footer = LQP_FOOTER_V1 if magic == LQP_MAGIC_V1 else LQS_FOOTER_V3
            if footer != expected_footer:
                raise ValueError(f"Corrupt archive footer {footer!r} (expected {expected_footer!r})")
            fh.seek(manifest_offset)
            raw = fh.read(manifest_len)
        return json.loads(raw.decode("utf-8"))

    def list_tensors(self) -> List[dict]:
        return list(self.manifest.get("tensors", []))

    def total_base_parameters(self) -> int:
        total = 0
        for t in self.manifest.get("tensors", []):
            shape = t.get("shape", [])
            n = 1
            for d in shape:
                n *= int(d)
            total += n
        return total

    def read_raw_tensor_bytes(self, name: str) -> Tuple[bytes, str, List[int]]:
        """Read a raw_passthrough tensor OR decode a bit-exact lqs3_* tensor to raw IEEE-754 bytes."""
        t = self.tensors_by_name[name]
        enc = t["encoding"]
        dt = t["dtype"]
        shape = list(t["shape"])
        out = bytearray()
        with self.path.open("rb") as fh:
            for ch in t["chunks"]:
                fh.seek(ch["offset"])
                blob = fh.read(ch["length"])
                if enc == "raw_passthrough":
                    out.extend(blob)
                elif enc.startswith("lqs3_"):
                    out.extend(decode_lossless_chunk(blob, dt))
                else:
                    raise ValueError(f"Tensor {name!r} uses packed encoding {enc!r}; call read_packed_tensor().")
        return bytes(out), dt, shape

    def read_packed_tensor(self, name: str) -> dict:
        """Read and row-reassemble an lqp1_* packed Base-3/Base-5 tensor directly from disk."""
        t = self.tensors_by_name[name]
        enc = t["encoding"]
        if not enc.startswith("lqp1_"):
            raise ValueError(f"Tensor {name!r} is not packed ({enc!r})")

        total_rows = 0
        cols = 0
        k_pad = 0
        gpr = 0
        base = 0
        digits = 0
        scales_all = bytearray()
        packed_all = bytearray()

        with self.path.open("rb") as fh:
            for ch in t["chunks"]:
                fh.seek(ch["offset"])
                blob = fh.read(ch["length"])
                c_rows, c_cols, c_kpad, c_gpr, c_base, c_digits = struct.unpack_from("<IIIIII", blob, 0)
                if total_rows == 0:
                    cols, k_pad, gpr, base, digits = c_cols, c_kpad, c_gpr, c_base, c_digits
                else:
                    if (c_cols, c_kpad, c_gpr, c_base, c_digits) != (cols, k_pad, gpr, base, digits):
                        raise ValueError(f"Inconsistent chunk header inside packed tensor {name!r}")
                scales_len = c_rows * c_gpr * 4
                elems_per_byte = 4 if c_base == 3 else 2
                plane_row_bytes = c_kpad // elems_per_byte
                packed_len = c_rows * c_digits * plane_row_bytes

                off = 24
                scales_all.extend(blob[off : off + scales_len])
                off += scales_len
                packed_all.extend(blob[off : off + packed_len])
                total_rows += c_rows

        return {
            "name": name,
            "shape": [total_rows, cols],
            "rows": total_rows,
            "cols": cols,
            "k_pad": k_pad,
            "gpr": gpr,
            "base": base,
            "digits": digits,
            "group_size": k_pad // max(1, gpr),
            "scales_bytes": scales_all,
            "packed_bytes": packed_all,
        }


def dequantize_packed_matvec_oracle(packed_tensor: dict, x_pad: Sequence[float]) -> List[float]:
    """Exact Python float32 reference matching studio_runtime_cpu.c & studio_runtime_cuda.cu."""
    M = packed_tensor["rows"]
    K = packed_tensor["k_pad"]
    D = packed_tensor["digits"]
    base = packed_tensor["base"]
    G = packed_tensor["group_size"]
    gpr = packed_tensor["gpr"]
    scales = array.array("f")
    scales.frombytes(packed_tensor["scales_bytes"])
    packed = packed_tensor["packed_bytes"]

    elems_per_byte = 4 if base == 3 else 2
    plane_row_bytes = K // elems_per_byte
    trit_lut = (0, 1, -1, 0)

    y_ref = [0.0] * M
    for r in range(M):
        total = 0.0
        for g in range(gpr):
            c0 = g * G
            g_acc = 0.0
            for c in range(c0, c0 + G):
                q = 0
                for d_msb in range(D):
                    pb = (r * D + d_msb) * plane_row_bytes
                    if base == 3:
                        code = (packed[pb + (c >> 2)] >> ((c & 3) * 2)) & 0x3
                        digit = trit_lut[code]
                    else:
                        bval = packed[pb + (c >> 1)]
                        nib = (bval & 0xF) if ((c & 1) == 0) else ((bval >> 4) & 0xF)
                        digit = (nib - 2) if nib <= 4 else 0
                    q = q * base + digit
                g_acc += q * x_pad[c]
            total += g_acc * scales[r * gpr + g]
        y_ref[r] = total
    return y_ref


def run_packed_tensor_cpu_matvec(
    cpu_lib: ctypes.CDLL,
    packed_tensor: dict,
    x_vec: Sequence[float],
) -> List[float]:
    """Execute the bundled native C DLL matvec directly on a packed tensor read from .lqp."""
    M = packed_tensor["rows"]
    K_pad = packed_tensor["k_pad"]
    D = packed_tensor["digits"]
    base = packed_tensor["base"]

    x_pad = list(x_vec) + [0.0] * max(0, K_pad - len(x_vec))
    x_arr = (ctypes.c_float * K_pad)(*x_pad[:K_pad])
    y_arr = (ctypes.c_float * M)()
    scales_buf = packed_tensor["scales_bytes"]
    packed_buf = packed_tensor["packed_bytes"]
    scales_arr = (ctypes.c_float * (len(scales_buf) // 4)).from_buffer(scales_buf)
    packed_arr = (ctypes.c_uint8 * len(packed_buf)).from_buffer(packed_buf)

    fn = cpu_lib.studio_cpu_matvec_b5_g128 if base == 5 else cpu_lib.studio_cpu_matvec_b3_g128
    rc = fn(packed_arr, scales_arr, x_arr, y_arr, M, K_pad, D)
    if rc != 0:
        raise RuntimeError(f"Native CPU matvec returned error code {rc} for {packed_tensor['name']}")
    return [float(y_arr[i]) for i in range(M)]


def verify_archive_matvec_on_disk(
    archive_path: str | Path,
    native_dir: str | Path,
    max_tensors: int = 3,
) -> dict:
    """Read real packed .lqp tensors from disk and verify native C DLL matvec vs exact Python oracle."""
    lib, lib_path, note = load_native_cpu_lib(native_dir)
    if lib is None:
        return {"status": "NO_NATIVE_LIB", "message": note}

    reader = StudioArchiveReader(archive_path)
    packed_entries = [t for t in reader.list_tensors() if t["encoding"].startswith("lqp1_")]
    if not packed_entries:
        return {
            "status": "PASS_LOSSLESS_ONLY",
            "format": reader.manifest.get("format"),
            "tensor_count": len(reader.list_tensors()),
            "base_param_count": reader.total_base_parameters(),
            "native_lib": lib_path.name if lib_path else None,
        }

    checked: List[dict] = []
    worst_diff = 0.0
    for t in packed_entries[:max_tensors]:
        pt = reader.read_packed_tensor(t["name"])
        k_pad = pt["k_pad"]
        x_pad = [((i % 17) - 8) * 0.125 for i in range(k_pad)]
        y_c = run_packed_tensor_cpu_matvec(lib, pt, x_pad)
        y_ref = dequantize_packed_matvec_oracle(pt, x_pad)
        max_diff = max((abs(a - b) for a, b in zip(y_c, y_ref)), default=0.0)
        worst_diff = max(worst_diff, max_diff)
        checked.append({
            "name": pt["name"],
            "shape": pt["shape"],
            "base": pt["base"],
            "digits": pt["digits"],
            "max_abs_diff": max_diff,
        })
        if max_diff > 1e-3:
            raise AssertionError(f"Archive matvec mismatch on {pt['name']}: max_abs_diff={max_diff}")

    return {
        "status": "PASS",
        "format": reader.manifest.get("format"),
        "native_lib": lib_path.name if lib_path else None,
        "base_param_count": reader.total_base_parameters(),
        "checked_tensors": checked,
        "worst_abs_diff": worst_diff,
    }


# ===========================================================================
# 3. Live PyTorch Growable Packed Causal LM Runtime (Lazy-Imported)
# ===========================================================================

def _raw_bytes_to_torch_tensor(raw_bytes: bytes, dt: str, shape: Sequence[int]):
    import torch

    if dt == "BF16":
        t = torch.frombuffer(bytearray(raw_bytes), dtype=torch.bfloat16)
    elif dt == "F16":
        t = torch.frombuffer(bytearray(raw_bytes), dtype=torch.float16)
    elif dt == "F32":
        t = torch.frombuffer(bytearray(raw_bytes), dtype=torch.float32)
    elif dt == "I64":
        t = torch.frombuffer(bytearray(raw_bytes), dtype=torch.int64)
    elif dt == "I32":
        t = torch.frombuffer(bytearray(raw_bytes), dtype=torch.int32)
    elif dt == "U8":
        t = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
    else:
        raise ValueError(f"Unsupported tensor dtype for PyTorch load: {dt}")
    return t.clone().reshape(*shape)


def _unpack_packed_to_torch_fp32(
    w_packed,
    w_scale,
    rows: int,
    cols: int,
    k_pad: int,
    base: int,
    digits: int,
    group_size: int,
):
    """Transiently unpack Base-3 / Base-5 digits into FP32 for prefill (freed immediately after matmul)."""
    import torch

    dev = w_packed.device
    gpr = k_pad // group_size
    if base == 3:
        # w_packed: (rows, D, k_pad // 4) uint8 -> 4 trits/byte (0->0, 1->+1, 2->-1)
        # CUDA advanced indexing requires long/int/byte/bool indices (int16 crashes on CUDA!).
        lut = torch.tensor([0, 1, -1, 0], dtype=torch.int16, device=dev)
        p = w_packed.to(torch.int16)
        c0 = lut[(p & 0x3).long()]
        c1 = lut[((p >> 2) & 0x3).long()]
        c2 = lut[((p >> 4) & 0x3).long()]
        c3 = lut[((p >> 6) & 0x3).long()]
        digits_t = torch.stack((c0, c1, c2, c3), dim=-1).reshape(rows, digits, k_pad)
    else:
        # w_packed: (rows, D, k_pad // 2) uint8 -> 2 nibbles/byte (nib - 2, invalid >4 clamped to 0)
        p = w_packed.to(torch.int16)
        n0 = p & 0xF
        n1 = (p >> 4) & 0xF
        d0 = torch.where(n0 <= 4, n0 - 2, torch.zeros_like(n0))
        d1 = torch.where(n1 <= 4, n1 - 2, torch.zeros_like(n1))
        digits_t = torch.stack((d0, d1), dim=-1).reshape(rows, digits, k_pad)

    q = torch.zeros((rows, k_pad), dtype=torch.int32, device=dev)
    for d_msb in range(digits):
        q = q * base + digits_t[:, d_msb, :].to(torch.int32)

    w = (q.reshape(rows, gpr, group_size).to(torch.float32) * w_scale.unsqueeze(-1)).reshape(rows, k_pad)
    return w[:, :cols] if cols != k_pad else w


def _pack_torch_matrix_radix(w_f32, base: int = 5, digits: int = 2) -> dict:
    """Pack a 2D float32 growth matrix into balanced Base-5 (4-bit nibbles) or Base-3 (2-bit trits)."""
    import torch

    rows, cols = int(w_f32.shape[0]), int(w_f32.shape[1])
    elems_per_byte = 4 if base == 3 else 2
    k_pad = ((cols + elems_per_byte - 1) // elems_per_byte) * elems_per_byte
    plane_row_bytes = k_pad // elems_per_byte
    max_q = (base ** digits - 1) // 2
    half = base // 2

    w = w_f32.detach().to(dtype=torch.float32)
    if k_pad != cols:
        w_pad = torch.zeros((rows, k_pad), dtype=torch.float32, device=w.device)
        w_pad[:, :cols] = w
    else:
        w_pad = w

    amax = w_pad.abs().amax(dim=1)
    scales = torch.where(amax > 0.0, amax / float(max_q), torch.zeros_like(amax))
    inv_scales = torch.where(scales > 0.0, 1.0 / scales, torch.zeros_like(scales))
    q = torch.round(w_pad * inv_scales.unsqueeze(1)).to(torch.int32).clamp(-max_q, max_q)

    # Measure quantization fidelity on unpadded columns
    w_hat = (q.to(torch.float32) * scales.unsqueeze(1))[:, :cols]
    sq_err = float(((w - w_hat) ** 2).sum().item())
    sq_ref = float((w ** 2).sum().item())

    packed = torch.empty((rows, digits, plane_row_bytes), dtype=torch.uint8, device=w.device)
    rem = q.clone()
    for d_lsb in range(digits):
        rm = torch.remainder(rem, base)
        rm = torch.where(rm > half, rm - base, rm)
        rem = (rem - rm) // base
        d_msb = (digits - 1) - d_lsb
        if base == 3:
            codes = torch.where(rm == 0, 0, torch.where(rm > 0, 1, 2)).to(torch.uint8)
            c4 = codes.reshape(rows, plane_row_bytes, 4)
            packed[:, d_msb, :] = c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)
        else:
            codes = (rm + 2).to(torch.uint8)
            c2 = codes.reshape(rows, plane_row_bytes, 2)
            packed[:, d_msb, :] = c2[:, :, 0] | (c2[:, :, 1] << 4)

    return {
        "packed": packed.contiguous(),
        "scales": scales.contiguous(),
        "rows": rows,
        "cols": cols,
        "k_pad": k_pad,
        "base": base,
        "digits": digits,
        "sq_err": sq_err,
        "sq_ref": sq_ref,
    }


def _unpack_torch_matrix_radix(packed, scales, rows: int, cols: int, k_pad: int, base: int, digits: int):
    import torch

    dev = packed.device
    if base == 3:
        lut = torch.tensor([0, 1, -1, 0], dtype=torch.int16, device=dev)
        p = packed.to(torch.int16)
        digits_t = torch.stack(
            (
                lut[(p & 0x3).long()],
                lut[((p >> 2) & 0x3).long()],
                lut[((p >> 4) & 0x3).long()],
                lut[((p >> 6) & 0x3).long()],
            ),
            dim=-1,
        ).reshape(rows, digits, k_pad)
    else:
        p = packed.to(torch.int16)
        n0 = p & 0xF
        n1 = (p >> 4) & 0xF
        d0 = torch.where(n0 <= 4, n0 - 2, torch.zeros_like(n0))
        d1 = torch.where(n1 <= 4, n1 - 2, torch.zeros_like(n1))
        digits_t = torch.stack((d0, d1), dim=-1).reshape(rows, digits, k_pad)

    q = torch.zeros((rows, k_pad), dtype=torch.int32, device=dev)
    for d_msb in range(digits):
        q = q * base + digits_t[:, d_msb, :].to(torch.int32)
    w = q.to(torch.float32) * scales.unsqueeze(1)
    return w[:, :cols] if cols != k_pad else w


def build_studio_packed_linear_class():
    """Lazily build the PyTorch StudioPackedLinear nn.Module class."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LoRAGrowthBlock(nn.Module):
        def __init__(self, shard_id: str, in_features: int, out_features: int, rank: int, alpha: float) -> None:
            super().__init__()
            self.shard_id = shard_id
            self.kind = "lora_shard"
            self.rank = int(rank)
            self.alpha = float(alpha)
            self.scaling = self.alpha / float(max(1, self.rank))
            self.frozen = False
            self.A = nn.Parameter(torch.empty((self.rank, in_features), dtype=torch.float32))
            self.B = nn.Parameter(torch.zeros((out_features, self.rank), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            # B stays exact zeros -> mathematically function-preserving at birth!

        def forward(self, x):
            x_f = x.to(self.A.dtype)
            return F.linear(F.linear(x_f, self.A), self.B) * self.scaling

    class NeuronExpansionBlock(nn.Module):
        def __init__(self, shard_id: str, in_features: int, out_features: int, delta_hidden: int) -> None:
            super().__init__()
            self.shard_id = shard_id
            self.kind = "neuron_expansion"
            self.delta_hidden = int(delta_hidden)
            self.frozen = False
            self.w_in = nn.Parameter(torch.empty((self.delta_hidden, in_features), dtype=torch.float32))
            self.w_out = nn.Parameter(torch.zeros((out_features, self.delta_hidden), dtype=torch.float32))
            nn.init.kaiming_uniform_(self.w_in, a=math.sqrt(5))
            # w_out stays exact zeros -> mathematically function-preserving at birth!

        def forward(self, x):
            x_f = x.to(self.w_in.dtype)
            return F.linear(F.silu(F.linear(x_f, self.w_in)), self.w_out)

    class PackedRadixGrowthBlock(nn.Module):
        """Frozen growth shard stored natively in balanced Base-5 (4-bit) or Base-3 (2-bit) uint8!"""

        def __init__(
            self,
            shard_id: str,
            kind: str,
            in_features: int,
            out_features: int,
            inner_dim: int,
            base: int,
            digits: int,
            scaling: float,
            p1, s1, k_pad1: int,
            p2, s2, k_pad2: int,
        ) -> None:
            super().__init__()
            self.shard_id = shard_id
            self.kind = kind
            self.in_features = int(in_features)
            self.out_features = int(out_features)
            self.inner_dim = int(inner_dim)
            self.base = int(base)
            self.digits = int(digits)
            self.scaling = float(scaling)
            self.k_pad1 = int(k_pad1)
            self.k_pad2 = int(k_pad2)
            self.frozen = True
            self.register_buffer("p1", p1, persistent=True)
            self.register_buffer("s1", s1, persistent=True)
            self.register_buffer("p2", p2, persistent=True)
            self.register_buffer("s2", s2, persistent=True)

        def forward(self, x):
            x_f = x.to(dtype=torch.float32)
            w1 = _unpack_torch_matrix_radix(self.p1, self.s1, self.inner_dim, self.in_features, self.k_pad1, self.base, self.digits)
            h = F.linear(x_f, w1)
            del w1
            if self.kind == "neuron_expansion":
                h = F.silu(h)
            w2 = _unpack_torch_matrix_radix(self.p2, self.s2, self.out_features, self.inner_dim, self.k_pad2, self.base, self.digits)
            y = F.linear(h, w2)
            del w2
            return (y * self.scaling) if self.kind == "lora_shard" else y

    class StudioPackedLinear(nn.Module):
        """Zero-BF16-copy packed Base-3/Base-5 linear layer with dynamic parameter growth overlays."""

        def __init__(
            self,
            packed_info: dict,
            bias_tensor: Optional[Any],
            device: Any,
            cpu_lib: Optional[ctypes.CDLL],
            cuda_lib: Optional[ctypes.CDLL],
        ) -> None:
            super().__init__()
            self.in_features = int(packed_info["cols"])
            self.out_features = int(packed_info["rows"])
            self.k_pad = int(packed_info["k_pad"])
            self.gpr = int(packed_info["gpr"])
            self.base = int(packed_info["base"])
            self.digits = int(packed_info["digits"])
            self.group_size = int(packed_info["group_size"])
            self._cpu_lib = cpu_lib
            self._cuda_lib = cuda_lib

            elems_per_byte = 4 if self.base == 3 else 2
            plane_row_bytes = self.k_pad // elems_per_byte
            p_t = torch.frombuffer(bytearray(packed_info["packed_bytes"]), dtype=torch.uint8).clone()
            p_t = p_t.reshape(self.out_features, self.digits, plane_row_bytes).to(device)
            s_t = torch.frombuffer(bytearray(packed_info["scales_bytes"]), dtype=torch.float32).clone()
            s_t = s_t.reshape(self.out_features, self.gpr).to(device)

            self.register_buffer("w_packed", p_t, persistent=True)
            self.register_buffer("w_scale", s_t, persistent=True)
            if bias_tensor is not None:
                self.register_buffer("bias_buf", bias_tensor.to(device=device, dtype=torch.float32), persistent=True)
            else:
                self.bias_buf = None

            # Stackable growth overlays (physically add real trainable parameters on demand!)
            self.growth_blocks = nn.ModuleList()

        def add_lora_shard(self, shard_id: str, rank: int, alpha: float) -> int:
            blk = LoRAGrowthBlock(shard_id, self.in_features, self.out_features, rank, alpha).to(self.w_packed.device)
            self.growth_blocks.append(blk)
            return rank * (self.in_features + self.out_features)

        def add_neuron_expansion(self, shard_id: str, delta_hidden: int) -> int:
            blk = NeuronExpansionBlock(shard_id, self.in_features, self.out_features, delta_hidden).to(self.w_packed.device)
            self.growth_blocks.append(blk)
            return delta_hidden * (self.in_features + self.out_features)

        def add_packed_radix_shard(self, shard_id: str, kind: str, inner_dim: int, base: int, digits: int, scaling: float, p1, s1, k_pad1: int, p2, s2, k_pad2: int) -> None:
            dev = self.w_packed.device
            blk = PackedRadixGrowthBlock(
                shard_id, kind, self.in_features, self.out_features, inner_dim,
                base, digits, scaling,
                p1.to(dev), s1.to(dev), k_pad1,
                p2.to(dev), s2.to(dev), k_pad2,
            )
            self.growth_blocks.append(blk)

        def pack_frozen_shard_in_place(self, shard_id: str, base: int, digits: int) -> Optional[dict]:
            """Convert a frozen FP32 growth block in-place into a compact Base-5/Base-3 PackedRadixGrowthBlock."""
            for idx, blk in enumerate(self.growth_blocks):
                if blk.shard_id != shard_id or isinstance(blk, PackedRadixGrowthBlock):
                    continue
                if not blk.frozen:
                    raise PermissionError(f"Freeze shard {shard_id} before packing to Base-{base}.")
                if getattr(blk, "kind", "") == "lora_shard":
                    r1 = _pack_torch_matrix_radix(blk.A, base=base, digits=digits)
                    r2 = _pack_torch_matrix_radix(blk.B, base=base, digits=digits)
                    inner_dim = blk.rank
                    scaling = blk.scaling
                else:
                    r1 = _pack_torch_matrix_radix(blk.w_in, base=base, digits=digits)
                    r2 = _pack_torch_matrix_radix(blk.w_out, base=base, digits=digits)
                    inner_dim = blk.delta_hidden
                    scaling = 1.0
                packed_blk = PackedRadixGrowthBlock(
                    shard_id, blk.kind, self.in_features, self.out_features, inner_dim,
                    base, digits, scaling,
                    r1["packed"], r1["scales"], r1["k_pad"],
                    r2["packed"], r2["scales"], r2["k_pad"],
                )
                self.growth_blocks[idx] = packed_blk
                return {
                    "kind": blk.kind,
                    "inner_dim": inner_dim,
                    "base": base,
                    "digits": digits,
                    "scaling": scaling,
                    "k_pad1": r1["k_pad"],
                    "k_pad2": r2["k_pad"],
                    "p1": r1["packed"].detach().cpu(),
                    "s1": r1["scales"].detach().cpu(),
                    "p2": r2["packed"].detach().cpu(),
                    "s2": r2["scales"].detach().cpu(),
                    "sq_err": r1["sq_err"] + r2["sq_err"],
                    "sq_ref": r1["sq_ref"] + r2["sq_ref"],
                }
            return None

        def freeze_shard(self, shard_id: str) -> None:
            for blk in self.growth_blocks:
                if blk.shard_id == shard_id:
                    blk.frozen = True
                    for p in blk.parameters():
                        p.requires_grad_(False)

        def _base_forward(self, x_2d, need_input_grad: bool = False):
            dev = self.w_packed.device
            n_tok = x_2d.shape[0]
            # Fast native DLL path ONLY when no autograd graph is needed, seq == 1, and exact G=128 ABI matches
            if (
                not need_input_grad
                and n_tok == 1
                and self.group_size == 128
                and self.w_packed.is_contiguous()
                and self.w_scale.is_contiguous()
            ):
                x_f32 = x_2d[0].to(device=dev, dtype=torch.float32).contiguous()
                if self.k_pad != self.in_features:
                    x_f32 = F.pad(x_f32, (0, self.k_pad - self.in_features))
                y_out = torch.empty((self.out_features,), dtype=torch.float32, device=dev)
                if dev.type == "cuda" and self._cuda_lib is not None:
                    fn = (
                        self._cuda_lib.studio_cuda_matvec_b5_g128
                        if self.base == 5
                        else self._cuda_lib.studio_cuda_matvec_b3_g128
                    )
                    stream_ptr = torch.cuda.current_stream(dev).cuda_stream
                    rc = fn(
                        ctypes.c_void_p(self.w_packed.data_ptr()),
                        ctypes.c_void_p(self.w_scale.data_ptr()),
                        ctypes.c_void_p(x_f32.data_ptr()),
                        ctypes.c_void_p(y_out.data_ptr()),
                        self.out_features,
                        self.k_pad,
                        self.digits,
                        ctypes.c_void_p(stream_ptr),
                    )
                    if rc == 0:
                        if self.bias_buf is not None:
                            y_out = y_out + self.bias_buf
                        return y_out.unsqueeze(0)
                elif dev.type == "cpu" and self._cpu_lib is not None:
                    fn = (
                        self._cpu_lib.studio_cpu_matvec_b5_g128
                        if self.base == 5
                        else self._cpu_lib.studio_cpu_matvec_b3_g128
                    )
                    rc = fn(
                        ctypes.cast(self.w_packed.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
                        ctypes.cast(self.w_scale.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                        ctypes.cast(x_f32.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                        ctypes.cast(y_out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
                        self.out_features,
                        self.k_pad,
                        self.digits,
                    )
                    if rc == 0:
                        if self.bias_buf is not None:
                            y_out = y_out + self.bias_buf
                        return y_out.unsqueeze(0)

            # Prefill (seq > 1), gradient-flow pass, or non-G128 fallback:
            # Unpack frozen base weights strictly under no_grad() (zero grad on base weights!),
            # then run F.linear so upstream growth-shard gradients flow cleanly when training!
            with torch.no_grad():
                w_tmp = _unpack_packed_to_torch_fp32(
                    self.w_packed, self.w_scale,
                    self.out_features, self.in_features, self.k_pad,
                    self.base, self.digits, self.group_size,
                )
            y = F.linear(x_2d.to(device=dev, dtype=torch.float32), w_tmp, self.bias_buf)
            del w_tmp
            return y

        def forward(self, x):
            orig_dev = x.device
            orig_dtype = x.dtype
            dev = self.w_packed.device
            orig_shape = x.shape[:-1]
            x_2d = x.reshape(-1, self.in_features)
            need_input_grad = bool(torch.is_grad_enabled() and x_2d.requires_grad)

            if need_input_grad:
                y = self._base_forward(x_2d, need_input_grad=True)
            else:
                with torch.no_grad():
                    y = self._base_forward(x_2d, need_input_grad=False)

            if len(self.growth_blocks) > 0:
                x_local = x_2d.to(device=dev)
                delta = None
                for blk in self.growth_blocks:
                    d = blk(x_local)
                    delta = d if delta is None else (delta + d)
                if delta is not None:
                    y = y + delta

            return y.reshape(*orig_shape, self.out_features).to(device=orig_dev, dtype=orig_dtype)

    class GrowableDenseLinear(nn.Module):
        """Growable wrapper for frozen 100% Bit-Exact Lossless (.lqs) linear layers!"""

        def __init__(self, base_linear: nn.Linear) -> None:
            super().__init__()
            self.in_features = int(base_linear.in_features)
            self.out_features = int(base_linear.out_features)
            self.register_buffer("w_frozen", base_linear.weight.detach(), persistent=True)
            if base_linear.bias is not None:
                self.register_buffer("bias_buf", base_linear.bias.detach(), persistent=True)
            else:
                self.bias_buf = None
            self.growth_blocks = nn.ModuleList()

        @property
        def w_packed(self):
            return self.w_frozen

        def add_lora_shard(self, shard_id: str, rank: int, alpha: float) -> int:
            blk = LoRAGrowthBlock(shard_id, self.in_features, self.out_features, rank, alpha).to(self.w_frozen.device)
            self.growth_blocks.append(blk)
            return rank * (self.in_features + self.out_features)

        def add_neuron_expansion(self, shard_id: str, delta_hidden: int) -> int:
            blk = NeuronExpansionBlock(shard_id, self.in_features, self.out_features, delta_hidden).to(self.w_frozen.device)
            self.growth_blocks.append(blk)
            return delta_hidden * (self.in_features + self.out_features)

        def add_packed_radix_shard(self, shard_id: str, kind: str, inner_dim: int, base: int, digits: int, scaling: float, p1, s1, k_pad1: int, p2, s2, k_pad2: int) -> None:
            dev = self.w_frozen.device
            blk = PackedRadixGrowthBlock(
                shard_id, kind, self.in_features, self.out_features, inner_dim,
                base, digits, scaling,
                p1.to(dev), s1.to(dev), k_pad1,
                p2.to(dev), s2.to(dev), k_pad2,
            )
            self.growth_blocks.append(blk)

        def pack_frozen_shard_in_place(self, shard_id: str, base: int, digits: int) -> Optional[dict]:
            return StudioPackedLinear.pack_frozen_shard_in_place(self, shard_id, base, digits)

        def freeze_shard(self, shard_id: str) -> None:
            for blk in self.growth_blocks:
                if blk.shard_id == shard_id:
                    blk.frozen = True
                    for p in blk.parameters():
                        p.requires_grad_(False)

        def forward(self, x):
            orig_dev = x.device
            orig_dtype = x.dtype
            dev = self.w_frozen.device
            orig_shape = x.shape[:-1]
            x_2d = x.reshape(-1, self.in_features).to(device=dev)
            y = F.linear(x_2d.to(self.w_frozen.dtype), self.w_frozen, self.bias_buf).to(dtype=torch.float32)
            if len(self.growth_blocks) > 0:
                delta = None
                for blk in self.growth_blocks:
                    d = blk(x_2d)
                    delta = d if delta is None else (delta + d)
                if delta is not None:
                    y = y + delta
            return y.reshape(*orig_shape, self.out_features).to(device=orig_dev, dtype=orig_dtype)

    return StudioPackedLinear, GrowableDenseLinear


_NON_TEXT_TOWER_TOKENS = (
    "visual.",
    "vision_tower.",
    "vision_model.",
    "audio_tower.",
    "audio_model.",
    "multi_modal_projector.",
    "talker.",
    "token2wav.",
)


def resolve_text_config(hf_cfg: Any) -> Any:
    """Safely extract the text sub-config from plain OR composite multimodal/Omni HF configs."""
    if hf_cfg is None:
        return None
    if hasattr(hf_cfg, "get_text_config") and callable(hf_cfg.get_text_config):
        try:
            tc = hf_cfg.get_text_config()
            if tc is not None:
                return tc
        except Exception:
            pass
    thinker_cfg = getattr(hf_cfg, "thinker_config", None)
    if thinker_cfg is not None:
        if hasattr(thinker_cfg, "get_text_config") and callable(thinker_cfg.get_text_config):
            try:
                tc = thinker_cfg.get_text_config()
                if tc is not None:
                    return tc
            except Exception:
                pass
        tc = getattr(thinker_cfg, "text_config", None)
        return tc if tc is not None else thinker_cfg
    tc = getattr(hf_cfg, "text_config", None)
    return tc if tc is not None else hf_cfg


def resolve_text_lm(model: Any) -> Tuple[Any, str]:
    """Return `(text_lm_module, module_prefix)` for text generation and local/online learning.

    Composite multimodal checkpoints like `Qwen2_5OmniForConditionalGeneration` load all
    `thinker.*`/`talker.*`/`token2wav.*` weights on the root object, but do NOT implement
    a bare root `forward(input_ids=...)` — text generation & learning MUST route through
    `model.thinker`. Plain Causal LMs return `(model, "")`.
    """
    thinker = getattr(model, "thinker", None)
    if thinker is not None:
        return thinker, "thinker."
    fwd = getattr(type(model), "forward", None)
    if getattr(fwd, "__name__", "") == "_forward_unimplemented":
        lm = getattr(model, "language_model", None)
        if lm is not None:
            return lm, "language_model."
    return model, ""


def safe_get_output_embeddings(lm: Any) -> Any:
    """Safely retrieve output lm_head without crashing on NotImplementedError in composite wrappers."""
    if hasattr(lm, "get_output_embeddings") and callable(lm.get_output_embeddings):
        try:
            emb = lm.get_output_embeddings()
            if emb is not None:
                return emb
        except (NotImplementedError, AttributeError):
            pass
    head = getattr(lm, "lm_head", None)
    if head is not None:
        return head
    sub_lm = getattr(lm, "language_model", None)
    if sub_lm is not None and sub_lm is not lm:
        return safe_get_output_embeddings(sub_lm)
    return None


def safe_get_input_embeddings(lm: Any) -> Any:
    """Safely retrieve input token embeddings without crashing on NotImplementedError."""
    if hasattr(lm, "get_input_embeddings") and callable(lm.get_input_embeddings):
        try:
            emb = lm.get_input_embeddings()
            if emb is not None:
                return emb
        except (NotImplementedError, AttributeError):
            pass
    inner = getattr(lm, "model", None)
    if inner is not None:
        emb = getattr(inner, "embed_tokens", None)
        if emb is not None:
            return emb
    sub_lm = getattr(lm, "language_model", None)
    if sub_lm is not None and sub_lm is not lm:
        return safe_get_input_embeddings(sub_lm)
    return None


def collect_text_growable_modules(model: Any) -> Dict[str, Any]:
    """Collect growable linear layers inside the active text LM backbone (excluding vision/audio/talker towers)."""
    text_lm, prefix = resolve_text_lm(model)
    text_only: Dict[str, Any] = {}
    all_text_lm: Dict[str, Any] = {}
    for rel_name, mod in text_lm.named_modules():
        if not (hasattr(mod, "add_lora_shard") and hasattr(mod, "w_packed")):
            continue
        full_name = f"{prefix}{rel_name}" if (prefix and rel_name) else (rel_name or prefix.rstrip("."))
        all_text_lm[full_name] = mod
        low = rel_name.lower()
        if any(tok in low for tok in _NON_TEXT_TOWER_TOKENS):
            continue
        text_only[full_name] = mod
    if text_only:
        return text_only
    if all_text_lm:
        return all_text_lm
    out: Dict[str, Any] = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "add_lora_shard") and hasattr(mod, "w_packed"):
            out[name] = mod
    return out


def _config_has_auto_map(model_files_dir: Path) -> bool:
    """Return True if local config.json declares custom HuggingFace auto_map code."""
    cfg_path = Path(model_files_dir) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return isinstance(raw.get("auto_map"), dict) and bool(raw["auto_map"])
    except (OSError, json.JSONDecodeError):
        return False


def _instantiate_model_from_config(hf_cfg: Any, torch_dtype: Any, trust_remote_code: bool = False) -> Any:
    """Resolve the model's declared HF architecture directly before touching AutoModel registries.

    Avoids `AutoModelForCausalLM.from_config()` error-path full-registry walks that can be
    poisoned by unrelated broken optional packages in a user's Python environment (e.g. xlstm).
    Automatically honors `trust_remote_code=True` when local `config.json` declares `auto_map`.
    """
    import transformers

    has_auto_map = bool(getattr(hf_cfg, "auto_map", None))
    if not (trust_remote_code and has_auto_map):
        arch_names = list(getattr(hf_cfg, "architectures", None) or [])
        candidates: List[str] = []
        for arch in arch_names:
            if arch not in candidates:
                candidates.append(arch)
            if arch.endswith("Model"):
                stem = arch[: -len("Model")]
                for suffix in ("ForConditionalGeneration", "ForCausalLM"):
                    c = f"{stem}{suffix}"
                    if c not in candidates:
                        candidates.append(c)
            else:
                for suffix in ("ForConditionalGeneration", "ForCausalLM"):
                    if not arch.endswith(suffix):
                        c = f"{arch}{suffix}"
                        if c not in candidates:
                            candidates.append(c)

        for cand in candidates:
            cls = getattr(transformers, cand, None)
            if cls is None or not isinstance(cls, type):
                continue
            try:
                if hasattr(cls, "_from_config"):
                    return cls._from_config(hf_cfg, torch_dtype=torch_dtype)
            except TypeError:
                try:
                    return cls._from_config(hf_cfg)
                except Exception:
                    pass
            except Exception:
                pass
            try:
                return cls(hf_cfg)
            except Exception:
                continue

    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_config(
            hf_cfg, torch_dtype=torch_dtype, trust_remote_code=trust_remote_code
        )
    except TypeError:
        return AutoModelForCausalLM.from_config(hf_cfg, trust_remote_code=trust_remote_code)


class _ByteBatchEncoding(dict):
    """Minimal HF-compatible encoding container returned by ByteLevelTokenizer."""

    def __init__(self, input_ids: Any) -> None:
        super().__init__(input_ids=input_ids)
        self.input_ids = input_ids


class ByteLevelTokenizer:
    """Pure UTF-8 Byte-Level Language Model (BLM) codec (V=256, raw bytes 0..255, zero BPE/subword).

    Matches Lucy's byte-level architecture (V=256 raw UTF-8 bytes) so BLM checkpoints run natively
    in StudioLiveModel without ever introducing or requiring a subword/BPE tokenizer.
    """

    vocab_size: int = 256
    is_byte_level: bool = True
    chat_template: None = None

    def __init__(self, eos_byte: int = 0, pad_byte: int = 0) -> None:
        if not (0 <= int(eos_byte) <= 255) or not (0 <= int(pad_byte) <= 255):
            raise ValueError("Byte-level EOS/PAD IDs must lie in 0..255.")
        self.eos_token_id: int = int(eos_byte)
        self.pad_token_id: int = int(pad_byte)

    def encode(self, text: str) -> List[int]:
        return list((text or "").encode("utf-8"))

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        raw = bytearray()
        for tid in token_ids:
            iv = int(tid)
            if skip_special_tokens and iv in (self.eos_token_id, self.pad_token_id):
                continue
            if 0 <= iv <= 255:
                raw.append(iv)
        return bytes(raw).decode("utf-8", errors="replace")

    def convert_tokens_to_ids(self, tok: str) -> int:
        # Pure BLM has no special subword string tokens
        return -1

    def __call__(self, text: str, return_tensors: Optional[str] = None) -> _ByteBatchEncoding:
        ids = self.encode(text)
        if not ids:
            ids = [self.pad_token_id]
        if return_tensors == "pt":
            import torch
            return _ByteBatchEncoding(torch.tensor([ids], dtype=torch.long))
        return _ByteBatchEncoding(ids)


_SUBWORD_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "tokenizer.model",
    "spiece.model",
)


def select_model_tokenizer(
    model_files_dir: Path,
    text_cfg: Any = None,
    mode: str = "auto",
) -> Tuple[Any, bool]:
    """Choose ByteLevelTokenizer for BLMs (including Lucy) or HF AutoTokenizer for subword checkpoints.

    Selects pure byte-level (`V=256`, zero BPE/subword) whenever:
      - `mode == "byte"`, OR
      - `text_cfg` declares `byte_level=True` or `vocab_size <= 256` or a byte-level `model_type`, OR
      - No subword tokenizer files exist in `model_files_dir`.
    """
    norm_mode = (mode or "auto").lower().strip()
    if norm_mode == "byte":
        return ByteLevelTokenizer(), True

    is_blm_cfg = False
    if text_cfg is not None:
        if bool(getattr(text_cfg, "byte_level", False)):
            is_blm_cfg = True
        vsz = getattr(text_cfg, "vocab_size", None)
        if isinstance(vsz, int) and 0 < vsz <= 256:
            is_blm_cfg = True
        mtype = str(getattr(text_cfg, "model_type", "") or "").lower()
        if any(tok in mtype for tok in ("lucy", "blm", "byte")):
            is_blm_cfg = True

    has_subword_files = any((Path(model_files_dir) / fn).is_file() for fn in _SUBWORD_TOKENIZER_FILES)
    if is_blm_cfg or not has_subword_files:
        return ByteLevelTokenizer(), True

    from transformers import AutoTokenizer

    use_remote = _config_has_auto_map(Path(model_files_dir))
    tok = AutoTokenizer.from_pretrained(
        str(model_files_dir), local_files_only=True, trust_remote_code=use_remote
    )
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    return tok, False


def _extract_rope_theta(cfg: Any, default_theta: float = 10000.0) -> float:
    """Read RoPE base theta across legacy (`rope_theta`) and newer (`rope_parameters`) HF configs."""
    if cfg is None:
        return default_theta
    rp = getattr(cfg, "rope_parameters", None)
    if isinstance(rp, dict):
        if "rope_theta" in rp and rp["rope_theta"] is not None:
            return float(rp["rope_theta"])
        for sub in rp.values():
            if isinstance(sub, dict) and sub.get("rope_theta") is not None:
                return float(sub["rope_theta"])
    theta = getattr(cfg, "rope_theta", None)
    if theta is not None:
        return float(theta)
    return default_theta


def _compute_standard_rope_inv_freq(
    dim: int,
    base_theta: float,
    device: Any,
    rope_scaling: Optional[dict] = None,
) -> Any:
    """Compute RoPE inverse frequencies (supports vanilla, linear, dynamic/YaRN/Llama3 fallback)."""
    import torch

    inv_freq = 1.0 / (
        float(base_theta) ** (torch.arange(0, int(dim), 2, dtype=torch.float32, device=device) / float(dim))
    )
    if isinstance(rope_scaling, dict):
        rtype = str(rope_scaling.get("type") or rope_scaling.get("rope_type") or "").lower()
        factor = float(rope_scaling.get("factor", 1.0) or 1.0)
        if rtype == "linear" and factor > 0.0:
            inv_freq = inv_freq / factor
        elif rtype == "yarn" and factor > 1.0:
            orig_max = float(rope_scaling.get("original_max_position_embeddings", 2048) or 2048)
            beta_fast = float(rope_scaling.get("beta_fast", 32.0) or 32.0)
            beta_slow = float(rope_scaling.get("beta_slow", 1.0) or 1.0)
            corr_dim = lambda b: (dim * math.log(orig_max / (b * 2.0 * math.pi))) / (2.0 * math.log(base_theta))
            low = max(math.floor(corr_dim(beta_fast)), 0)
            high = min(math.ceil(corr_dim(beta_slow)), dim - 1)
            idx = torch.arange(0, dim // 2, dtype=torch.float32, device=device)
            ramp = torch.clamp((idx - low) / max(high - low, 1e-3), 0.0, 1.0)
            inv_freq = inv_freq * (1.0 - ramp + ramp / factor)
        elif rtype == "llama3" and factor > 1.0:
            low_f = float(rope_scaling.get("low_freq_factor", 1.0) or 1.0)
            high_f = float(rope_scaling.get("high_freq_factor", 4.0) or 4.0)
            old_ctx = float(rope_scaling.get("original_max_position_embeddings", 8192) or 8192)
            low_wavelen = old_ctx / low_f
            high_wavelen = old_ctx / high_f
            wavelen = (2.0 * math.pi) / inv_freq
            inv_new = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
            smooth = (old_ctx / wavelen - low_f) / max(high_f - low_f, 1e-6)
            smoothed = (1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq
            is_med = (~(wavelen < high_wavelen)) & (~(wavelen > low_wavelen))
            inv_freq = torch.where(is_med, smoothed, inv_new)
    return inv_freq


def _materialize_meta_buffers_accurately(model: Any, hf_cfg: Any, text_cfg: Any, primary_device: Any) -> dict:
    """Reconstruct ALL non-persistent meta buffers accurately — NEVER zero-fill RoPE or causal masks!

    Fixes the perplexity floor bug where `with torch.device('meta')` left `freqs_cos`, `freqs_sin`,
    `cos_cached`, `sin_cached`, `original_inv_freq`, or causal masks on `meta`, and a blind
    `torch.zeros(...)` fallback wiped out rotary embeddings (collapsing attention to uniform average).
    """
    import inspect
    import torch

    default_hidden = int(getattr(text_cfg, "hidden_size", 2048) or 2048)
    default_heads = max(1, int(getattr(text_cfg, "num_attention_heads", 16) or 16))
    default_head_dim = int(getattr(text_cfg, "head_dim", None) or (default_hidden // default_heads))
    default_theta = _extract_rope_theta(text_cfg, default_theta=10000.0)
    default_rope_scaling = getattr(text_cfg, "rope_scaling", None)
    default_partial = float(getattr(text_cfg, "partial_rotary_factor", 1.0) or 1.0)

    reconstructed: List[str] = []
    zero_fallback: List[str] = []

    # Pass 1: Official HuggingFace `rope_init_fn` & leaf parameter-free buffer module re-instantiation
    for mod_name, mod in model.named_modules():
        meta_bufs = {bname: buf for bname, buf in mod._buffers.items() if isinstance(buf, torch.Tensor) and buf.is_meta}
        if not meta_bufs:
            continue

        # 1a. Standard HF RotaryEmbedding with `rope_init_fn` (supports YaRN, Llama3, dynamic, linear, default)
        if "inv_freq" in meta_bufs and hasattr(mod, "rope_init_fn") and callable(mod.rope_init_fn):
            mod_cfg = getattr(mod, "config", None) or text_cfg
            inv_freq_res = None
            attn_scale = None
            for call_args in (
                (mod_cfg, primary_device),
                (mod_cfg,),
            ):
                try:
                    out = mod.rope_init_fn(*call_args)
                    if isinstance(out, tuple) and len(out) >= 1 and isinstance(out[0], torch.Tensor):
                        inv_freq_res = out[0].to(device=primary_device)
                        if len(out) >= 2 and out[1] is not None:
                            attn_scale = out[1]
                        break
                    if isinstance(out, torch.Tensor):
                        inv_freq_res = out.to(device=primary_device)
                        break
                except Exception:
                    continue
            if inv_freq_res is not None:
                mod.register_buffer("inv_freq", inv_freq_res, persistent=False)
                reconstructed.append(f"{mod_name}.inv_freq" if mod_name else "inv_freq")
                if "original_inv_freq" in meta_bufs or (
                    isinstance(getattr(mod, "original_inv_freq", None), torch.Tensor)
                    and getattr(mod, "original_inv_freq").is_meta
                ):
                    mod.original_inv_freq = inv_freq_res.clone()
                    if "original_inv_freq" in mod._buffers:
                        mod._buffers["original_inv_freq"] = inv_freq_res.clone()
                    reconstructed.append(f"{mod_name}.original_inv_freq" if mod_name else "original_inv_freq")
                if attn_scale is not None:
                    try:
                        mod.attention_scaling = float(attn_scale)
                    except Exception:
                        pass
                # Refresh meta_bufs for this module
                meta_bufs = {bname: buf for bname, buf in mod._buffers.items() if isinstance(buf, torch.Tensor) and buf.is_meta}
                if not meta_bufs:
                    continue

        # 1b. Parameter-free leaf submodule (e.g. standalone RotaryEmbedding or mask helper):
        #     Re-instantiate cleanly on CPU and copy exact non-persistent buffers!
        has_any_params = any(True for _ in mod.parameters())
        if not has_any_params:
            fresh = None
            mod_cfg = getattr(mod, "config", None) or text_cfg
            try:
                sig = inspect.signature(type(mod).__init__)
                params = [p for p in list(sig.parameters.values())[1:] if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
                if len(params) == 0:
                    fresh = type(mod)()
                elif params[0].name in ("config", "cfg"):
                    fresh = type(mod)(mod_cfg)
            except Exception:
                fresh = None
            if fresh is not None:
                for bname, buf in list(meta_bufs.items()):
                    fbuf = fresh._buffers.get(bname)
                    if isinstance(fbuf, torch.Tensor) and (not fbuf.is_meta) and tuple(fbuf.shape) == tuple(buf.shape):
                        mod._buffers[bname] = fbuf.to(device=primary_device, dtype=buf.dtype)
                        reconstructed.append(f"{mod_name}.{bname}" if mod_name else bname)
                if hasattr(fresh, "attention_scaling"):
                    try:
                        mod.attention_scaling = fresh.attention_scaling
                    except Exception:
                        pass
                meta_bufs = {bname: buf for bname, buf in mod._buffers.items() if isinstance(buf, torch.Tensor) and buf.is_meta}
                if not meta_bufs:
                    continue

        # 1c. Module-level `precompute_freqs_cis` (e.g. MiniMindModel `freqs_cos` & `freqs_sin`)
        cos_key = next((k for k in ("freqs_cos", "cos_cached", "cos") if k in meta_bufs), None)
        sin_key = next((k for k in ("freqs_sin", "sin_cached", "sin") if k in meta_bufs), None)
        if cos_key is not None and sin_key is not None:
            cos_meta = meta_bufs[cos_key]
            sin_meta = meta_bufs[sin_key]
            mod_cfg = getattr(mod, "config", None) or text_cfg
            seq_len = int(cos_meta.shape[-2]) if cos_meta.ndim >= 2 else int(cos_meta.shape[0])
            rot_dim = int(cos_meta.shape[-1])
            theta = float(getattr(mod, "base", None) or _extract_rope_theta(mod_cfg, default_theta))
            r_scale = getattr(mod_cfg, "rope_scaling", None) or default_rope_scaling

            # First try calling the module's own upstream `precompute_freqs_cis` if defined!
            py_mod = sys.modules.get(type(mod).__module__)
            precomp_fn = getattr(py_mod, "precompute_freqs_cis", None) if py_mod is not None else None
            got_pair = None
            if callable(precomp_fn):
                try:
                    sig = inspect.signature(precomp_fn)
                    kw: Dict[str, Any] = {}
                    for pname in sig.parameters:
                        if pname == "dim":
                            kw["dim"] = rot_dim
                        elif pname in ("end", "max_position_embeddings", "seq_len"):
                            kw[pname] = seq_len
                        elif pname in ("rope_base", "theta", "base"):
                            kw[pname] = theta
                        elif pname == "rope_scaling":
                            kw["rope_scaling"] = r_scale
                    out_pair = precomp_fn(**kw)
                    if isinstance(out_pair, tuple) and len(out_pair) == 2:
                        c_t, s_t = out_pair
                        if isinstance(c_t, torch.Tensor) and isinstance(s_t, torch.Tensor):
                            got_pair = (c_t, s_t)
                except Exception:
                    got_pair = None

            if got_pair is None:
                # Exact general RoPE cos/sin fallback matching `cos_meta.shape`
                inv_f = _compute_standard_rope_inv_freq(rot_dim, theta, device=primary_device, rope_scaling=r_scale)
                t = torch.arange(seq_len, dtype=torch.float32, device=primary_device)
                freqs = torch.outer(t, inv_f)
                emb = torch.cat((freqs, freqs), dim=-1)
                c_t = torch.cos(emb)
                s_t = torch.sin(emb)
                if c_t.shape != cos_meta.shape:
                    # Handle (1, 1, seq, dim) or (seq, dim//2) layouts
                    if cos_meta.ndim >= 2 and c_t.shape[-1] == cos_meta.shape[-1] and c_t.shape[-2] == cos_meta.shape[-2]:
                        while c_t.ndim < cos_meta.ndim:
                            c_t = c_t.unsqueeze(0)
                            s_t = s_t.unsqueeze(0)
                    elif freqs.shape == cos_meta.shape:
                        c_t = torch.cos(freqs)
                        s_t = torch.sin(freqs)
                got_pair = (c_t, s_t)

            c_t, s_t = got_pair
            if tuple(c_t.shape) == tuple(cos_meta.shape) and tuple(s_t.shape) == tuple(sin_meta.shape):
                mod._buffers[cos_key] = c_t.to(device=primary_device, dtype=cos_meta.dtype)
                mod._buffers[sin_key] = s_t.to(device=primary_device, dtype=sin_meta.dtype)
                reconstructed.append(f"{mod_name}.{cos_key}" if mod_name else cos_key)
                reconstructed.append(f"{mod_name}.{sin_key}" if mod_name else sin_key)

        # 1d. Fallback for remaining `inv_freq` / `original_inv_freq`
        meta_bufs = {bname: buf for bname, buf in mod._buffers.items() if isinstance(buf, torch.Tensor) and buf.is_meta}
        if "inv_freq" in meta_bufs:
            inv_f = meta_bufs["inv_freq"]
            mod_cfg = getattr(mod, "config", None) or text_cfg
            m_hidden = int(getattr(mod_cfg, "hidden_size", default_hidden) or default_hidden)
            m_heads = max(1, int(getattr(mod_cfg, "num_attention_heads", default_heads) or default_heads))
            partial = float(getattr(mod_cfg, "partial_rotary_factor", default_partial) or default_partial)
            dim = (
                (int(inv_f.shape[0]) * 2 if inv_f.ndim == 1 and inv_f.shape[0] > 0 else None)
                or getattr(mod, "dim", None)
                or getattr(mod_cfg, "head_dim", None)
                or int((m_hidden // m_heads) * partial)
                or default_head_dim
            )
            base_theta = float(getattr(mod, "base", None) or _extract_rope_theta(mod_cfg, default_theta))
            r_scale = getattr(mod_cfg, "rope_scaling", None) or default_rope_scaling
            inv_freq = _compute_standard_rope_inv_freq(int(dim), base_theta, primary_device, rope_scaling=r_scale)
            mod.register_buffer("inv_freq", inv_freq.to(dtype=inv_f.dtype if inv_f.is_floating_point() else torch.float32), persistent=False)
            reconstructed.append(f"{mod_name}.inv_freq" if mod_name else "inv_freq")
            if "original_inv_freq" in meta_bufs:
                mod._buffers["original_inv_freq"] = inv_freq.clone()
                reconstructed.append(f"{mod_name}.original_inv_freq" if mod_name else "original_inv_freq")

    # Pass 2: Any remaining meta buffers (handle causal masks accurately; warn loudly on any zero fallback!)
    for name, buf in list(model.named_buffers()):
        if not buf.is_meta:
            continue
        parts = name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        attr = parts[-1]
        low = attr.lower()
        if any(tok in low for tok in ("mask", "causal", "tril", "bias")) and buf.ndim >= 2 and buf.shape[-1] == buf.shape[-2]:
            n_sz = int(buf.shape[-1])
            if buf.dtype == torch.bool:
                mat = torch.tril(torch.ones((n_sz, n_sz), dtype=torch.bool, device=primary_device))
            elif buf.is_floating_point():
                mat = torch.full((n_sz, n_sz), float("-inf"), dtype=buf.dtype, device=primary_device)
                mat = torch.triu(mat, diagonal=1)
            else:
                mat = torch.tril(torch.ones((n_sz, n_sz), dtype=buf.dtype, device=primary_device))
            while mat.ndim < buf.ndim:
                mat = mat.unsqueeze(0)
            parent._buffers[attr] = mat.expand(buf.shape).contiguous()
            reconstructed.append(name)
        else:
            parent._buffers[attr] = torch.zeros(buf.shape, dtype=buf.dtype, device=primary_device)
            zero_fallback.append(name)

    if zero_fallback:
        print(
            f"[LIVE LOADER WARN] Zero-filled {len(zero_fallback)} unrecognized meta buffer(s): "
            f"{zero_fallback[:8]} — run --diagnose-vs <orig_model_dir> to verify!"
        )
    return {"reconstructed": reconstructed, "zero_fallback": zero_fallback}


class StudioLiveModel:
    """Live Causal LM (Byte-Level BLM or HF multimodal/Omni) loaded directly from .lqp/.lqs with dynamic growth."""

    def __init__(
        self,
        pkg_root: str | Path,
        device_target: str = "hybrid",
        context_len: int = 4096,
        tokenizer_mode: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoConfig

        self.pkg_root = Path(pkg_root).resolve()
        self.cfg = json.loads((self.pkg_root / "runtime_config.json").read_text(encoding="utf-8"))
        self.weights_path = self.pkg_root / self.cfg["weights_file"]
        self.model_files_dir = self.pkg_root / "model_files"
        self.native_dir = self.pkg_root / "native"
        self.growth_dir = self.pkg_root / "growth"
        self.device_target = device_target.lower().strip()
        self.context_len = int(context_len)

        self.cpu_lib, _, self.cpu_note = load_native_cpu_lib(self.native_dir)
        self.cuda_lib, _, self.cuda_note = load_native_cuda_lib(self.native_dir)

        self.has_cuda = torch.cuda.is_available()
        if self.device_target == "vram" and not self.has_cuda:
            print("[WARN] CUDA GPU not detected; falling back to CPU RAM target.")
            self.device_target = "ram"
        self.primary_device = torch.device("cuda:0" if (self.device_target in ("vram", "hybrid") and self.has_cuda) else "cpu")

        self.reader = StudioArchiveReader(self.weights_path)
        self.base_param_count = self.reader.total_base_parameters()
        self.growth_bank = ParameterGrowthBank(
            self.growth_dir,
            base_param_count=self.base_param_count,
            base_orig_bytes=int(self.reader.manifest.get("total_orig_bytes", 0)),
            base_packed_bytes=self.weights_path.stat().st_size,
        )

        if not (self.model_files_dir / "config.json").is_file():
            raise FileNotFoundError(
                f"Missing {self.model_files_dir / 'config.json'}. Convert a model folder "
                "with config.json (plus optional tokenizer files for non-BLM checkpoints) to run live chat."
            )

        self.trust_remote_code = _config_has_auto_map(self.model_files_dir)
        hf_cfg = AutoConfig.from_pretrained(
            str(self.model_files_dir),
            local_files_only=True,
            trust_remote_code=self.trust_remote_code,
        )
        self.hf_cfg = hf_cfg
        self.text_cfg = resolve_text_config(hf_cfg)

        self.tokenizer, self.is_byte_level = select_model_tokenizer(
            self.model_files_dir, self.text_cfg, mode=tokenizer_mode
        )

        self.model = self._build_and_load_model(hf_cfg)
        self.text_lm, self.text_lm_prefix = resolve_text_lm(self.model)
        self.packed_modules: Dict[str, Any] = self._collect_packed_modules()
        self._restore_saved_growth_shards()

    def _build_and_load_model(self, hf_cfg):
        import torch

        StudioPackedLinear, GrowableDenseLinear = build_studio_packed_linear_class()

        # Choose a consistent active dtype matching checkpoint precision on CUDA (or FP32 on CPU)
        # so F16/F32 checkpoints are not silently rounded down to BF16.
        cfg_dtype_str = str(getattr(resolve_text_config(hf_cfg), "torch_dtype", "") or getattr(hf_cfg, "torch_dtype", "") or "").lower()
        if self.primary_device.type != "cuda":
            active_dtype = torch.float32
        elif "float16" in cfg_dtype_str or cfg_dtype_str == "fp16":
            active_dtype = torch.float16
        elif "float32" in cfg_dtype_str or cfg_dtype_str == "fp32":
            active_dtype = torch.float32
        else:
            active_dtype = torch.bfloat16

        with torch.device("meta"):
            model = _instantiate_model_from_config(
                hf_cfg,
                torch_dtype=active_dtype,
                trust_remote_code=self.trust_remote_code,
            )

        # Determine hybrid GPU budget (keep ~65% of free VRAM for packed weights + KV cache + growth headroom)
        gpu_budget_bytes = 0
        if self.device_target == "vram" and self.has_cuda:
            gpu_budget_bytes = 1 << 60
        elif self.device_target == "hybrid" and self.has_cuda:
            free_vram, _ = torch.cuda.mem_get_info(0)
            gpu_budget_bytes = int(free_vram * 0.65)
        gpu_used = 0

        tensors = self.reader.tensors_by_name
        packed_count = 0
        raw_count = 0

        # Helper to resolve module path (also supports Qwen2.5-Omni thinker.* / multimodal language_model.*)
        def _set_submodule(root, dotted: str, new_mod) -> None:
            parts = dotted.split(".")
            cur = root
            for p in parts[:-1]:
                cur = getattr(cur, p)
            setattr(cur, parts[-1], new_mod)

        def _get_submodule(root, dotted: str):
            cur = root
            for p in dotted.split("."):
                cur = getattr(cur, p)
            return cur

        def _resolve_mod_path(raw_mod_path: str) -> Optional[str]:
            candidates = [raw_mod_path]
            for prefix in ("thinker.", "language_model."):
                if raw_mod_path.startswith(prefix):
                    candidates.append(raw_mod_path[len(prefix):])
            # Some transformers versions nest the thinker's text decoder one level deeper
            # (thinker.model.layers/.norm/.embed_tokens -> thinker.model.language_model.*)
            # than the flat state_dict-style keys saved at conversion time expect. Confirmed
            # via real execution on an RTX 4090 against a real packaged Qwen2.5-Omni-3B: this
            # silently left 1441/1442 thinker parameters on the meta device (everything except
            # lm_head, which sits directly on thinker and isn't under .model at all), while
            # resolution "succeeded" often enough elsewhere (e.g. talker.*) that nothing raised.
            for cand in list(candidates):
                if ".model." in cand and ".model.language_model." not in cand:
                    candidates.append(cand.replace(".model.", ".model.language_model.", 1))
            for cand in candidates:
                try:
                    _get_submodule(model, cand)
                    return cand
                except AttributeError:
                    continue
            return None

        consumed_biases = set()
        skipped_archive_tensors: List[str] = []
        for name, tinfo in tensors.items():
            enc = tinfo["encoding"]
            if enc.startswith("lqp1_") and name.endswith(".weight"):
                raw_mod = name[:-len(".weight")]
                mod_name = _resolve_mod_path(raw_mod)
                if mod_name is None:
                    skipped_archive_tensors.append(name)
                    continue
                pt = self.reader.read_packed_tensor(name)
                est_bytes = len(pt["packed_bytes"]) + len(pt["scales_bytes"])
                if self.has_cuda and (gpu_used + est_bytes <= gpu_budget_bytes):
                    target_dev = torch.device("cuda:0")
                    gpu_used += est_bytes
                else:
                    target_dev = torch.device("cpu")

                bias_name = f"{raw_mod}.bias"
                bias_t = None
                if bias_name in tensors:
                    b_raw, b_dt, b_shape = self.reader.read_raw_tensor_bytes(bias_name)
                    bias_t = _raw_bytes_to_torch_tensor(b_raw, b_dt, b_shape)
                    consumed_biases.add(bias_name)

                packed_mod = StudioPackedLinear(pt, bias_t, target_dev, self.cpu_lib, self.cuda_lib)
                _set_submodule(model, mod_name, packed_mod)
                packed_count += 1

        # Load remaining non-packed tensors (embeddings, norms, lm_head, biases, or full .lqs lossless tensors)
        for name, tinfo in tensors.items():
            if name in consumed_biases or tinfo["encoding"].startswith("lqp1_"):
                if tinfo["encoding"].startswith("lqp1_") and not name.endswith(".weight"):
                    skipped_archive_tensors.append(name)
                continue
            raw_bytes, dt, shape = self.reader.read_raw_tensor_bytes(name)
            tensor = _raw_bytes_to_torch_tensor(raw_bytes, dt, shape)
            if dt in ("BF16", "F16", "F32"):
                tensor = tensor.to(dtype=active_dtype)
            tensor = tensor.to(self.primary_device)

            # This used to carry its own separate, slightly different candidate-path logic
            # than _resolve_mod_path's (above), which meant the .language_model. nesting fix
            # applied to packed tensors never reached non-packed ones (embeddings, norms,
            # lm_head). Confirmed via real execution: that gap silently left embed_tokens and
            # the final norm on the meta device even after the packed-layer fix. Route both
            # through the same resolver so they can't drift apart again.
            resolved = None
            mod_path_raw, attr = name.rsplit(".", 1) if "." in name else ("", name)
            cand_mod_path = _resolve_mod_path(mod_path_raw) if mod_path_raw else ""
            if cand_mod_path is not None:
                try:
                    parent = _get_submodule(model, cand_mod_path) if cand_mod_path else model
                    if (hasattr(parent, "_parameters") and attr in parent._parameters) or (
                        hasattr(parent, "_buffers") and attr in parent._buffers
                    ):
                        resolved = (parent, attr)
                except AttributeError:
                    pass
            if resolved is None:
                skipped_archive_tensors.append(name)
                continue
            parent, attr = resolved
            if hasattr(parent, "_parameters") and attr in parent._parameters:
                parent._parameters[attr] = torch.nn.Parameter(tensor, requires_grad=False)
            elif hasattr(parent, "_buffers") and attr in parent._buffers:
                parent._buffers[attr] = tensor
            raw_count += 1

        # Tie lm_head weights explicitly on the active text LM (safe for composite Omni/multimodal models)
        text_lm, _ = resolve_text_lm(model)
        text_cfg = resolve_text_config(hf_cfg)
        out_emb = safe_get_output_embeddings(text_lm)
        in_emb = safe_get_input_embeddings(text_lm)
        if out_emb is not None and in_emb is not None and hasattr(out_emb, "weight") and out_emb.weight.is_meta:
            out_emb.weight = in_emb.weight
        if getattr(text_cfg, "tie_word_embeddings", False) or getattr(hf_cfg, "tie_word_embeddings", False):
            for cand_m in (text_lm, model):
                if hasattr(cand_m, "tie_weights"):
                    try:
                        cand_m.tie_weights()
                    except Exception:
                        pass

        # If this is a 100% Bit-Exact Lossless (.lqs) seed (packed_count == 0), wrap transformer
        # Linear layers in GrowableDenseLinear so parameter growth & Lucy local learning work identically!
        if packed_count == 0:
            linear_targets = [
                (lname, mod)
                for lname, mod in model.named_modules()
                if isinstance(mod, torch.nn.Linear) and not lname.endswith("lm_head") and not mod.weight.is_meta
            ]
            for lname, lin_mod in linear_targets:
                _set_submodule(model, lname, GrowableDenseLinear(lin_mod))

        # Reconstruct ALL non-persistent meta buffers accurately (RoPE inv_freq, freqs_cos/freqs_sin,
        # cos_cached/sin_cached, original_inv_freq, causal masks) — NEVER zero-fill RoPE buffers!
        buf_report = _materialize_meta_buffers_accurately(model, hf_cfg, text_cfg, self.primary_device)

        # Post-load integrity check: flag any remaining meta parameters or unmatched archive tensors
        remaining_meta_params = [pname for pname, p in model.named_parameters() if p.is_meta]
        if remaining_meta_params:
            raise RuntimeError(
                f"[LIVE LOADER ERROR] {len(remaining_meta_params)} parameter(s) remained on meta device "
                f"after loading {self.weights_path.name}: {remaining_meta_params[:10]}"
            )
        if skipped_archive_tensors:
            print(
                f"[LIVE LOADER WARN] {len(skipped_archive_tensors)} archive tensor(s) had no matching module: "
                f"{skipped_archive_tensors[:8]}"
            )

        self.load_diagnostics = {
            "packed_count": packed_count,
            "raw_count": raw_count,
            "active_dtype": str(active_dtype),
            "reconstructed_buffers": buf_report["reconstructed"],
            "zero_fallback_buffers": buf_report["zero_fallback"],
            "skipped_archive_tensors": skipped_archive_tensors,
        }

        model.eval()
        print(
            f"[LIVE LOADER] Loaded {packed_count} packed Base-{self.cfg.get('base')} layers + "
            f"{raw_count} raw/lossless tensors | dtype={active_dtype} | primary={self.primary_device} | "
            f"reconstructed_bufs={len(buf_report['reconstructed'])} | "
            f"GPU packed={gpu_used / 1e6:.1f} MB | base_params={self.base_param_count:,}"
        )
        return model

    def _collect_packed_modules(self) -> Dict[str, Any]:
        return collect_text_growable_modules(self.model)

    def _select_target_modules(self, layers_spec: str) -> Dict[str, Any]:
        spec = layers_spec.lower().strip()
        if spec == "all":
            return dict(self.packed_modules)
        if spec == "mlp":
            sel = {k: v for k, v in self.packed_modules.items() if any(t in k for t in ("gate_proj", "up_proj", "down_proj", "mlp", "fc1", "fc2"))}
            return sel or dict(self.packed_modules)
        if spec == "attn":
            sel = {k: v for k, v in self.packed_modules.items() if any(t in k for t in ("q_proj", "k_proj", "v_proj", "o_proj", "attn"))}
            return sel or dict(self.packed_modules)
        if spec.startswith("top"):
            try:
                n = max(1, int(spec[3:]))
            except ValueError:
                n = 4
            keys = list(self.packed_modules.keys())
            return {k: self.packed_modules[k] for k in keys[-n * 4 :]}
        sel = {k: v for k, v in self.packed_modules.items() if spec in k}
        return sel or dict(self.packed_modules)

    def _restore_saved_growth_shards(self) -> None:
        import torch

        restored = 0
        for entry in self.growth_bank.list_shards():
            wfile = entry.get("weights_file")
            if not wfile or not wfile.endswith(".pt"):
                continue
            pt_path = self.growth_dir / wfile
            if not pt_path.is_file():
                continue
            state = torch.load(str(pt_path), map_location="cpu", weights_only=True)
            shard_id = entry["shard_id"]
            kind = entry["kind"]
            is_radix_packed = bool(entry.get("packed_radix"))
            for lname in entry.get("layers", {}):
                mod = self.packed_modules.get(lname)
                if mod is None:
                    continue
                if is_radix_packed and lname in state and "p1" in state[lname]:
                    st = state[lname]
                    pr = entry["packed_radix"]
                    mod.add_packed_radix_shard(
                        shard_id=shard_id,
                        kind=kind,
                        inner_dim=int(st["inner_dim"]),
                        base=int(pr["base"]),
                        digits=int(pr["digits"]),
                        scaling=float(st["scaling"]),
                        p1=st["p1"], s1=st["s1"], k_pad1=int(st["k_pad1"]),
                        p2=st["p2"], s2=st["s2"], k_pad2=int(st["k_pad2"]),
                    )
                else:
                    if kind == "lora_shard":
                        mod.add_lora_shard(shard_id, int(entry["rank"]), float(entry["alpha"]))
                    else:
                        mod.add_neuron_expansion(shard_id, int(entry["delta_hidden"]))
                    blk = mod.growth_blocks[-1]
                    if lname in state:
                        blk.load_state_dict(state[lname])
                    if entry.get("frozen", False):
                        mod.freeze_shard(shard_id)
            restored += 1
        if restored:
            s = self.growth_bank.summary()
            print(
                f"[PARAMETER GROWTH] Restored {restored} growth shard(s): "
                f"+{s['total_grown_params']:,} grown params (effective total={s['total_effective_params']:,})"
            )

    def _save_torch_shard(self, shard_id: str) -> int:
        import torch

        state = {}
        for lname, mod in self.packed_modules.items():
            for blk in mod.growth_blocks:
                if blk.shard_id == shard_id:
                    state[lname] = {k: v.detach().cpu() for k, v in blk.state_dict().items()}
        wfile = f"{shard_id}.pt"
        dst = self.growth_dir / wfile
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        torch.save(state, str(tmp))
        os.replace(tmp, dst)
        sz = dst.stat().st_size
        self.growth_bank.update_shard_storage(shard_id, wfile, sz)
        return sz

    def grow_parameters(
        self,
        kind: str = "lora_shard",
        rank: int = 8,
        delta_hidden: int = 32,
        layers: str = "mlp",
        name: str = "growth",
        alpha: Optional[float] = None,
    ) -> dict:
        """Dynamically grow brand-new trainable parameters onto the live model and persist immediately."""
        targets = self._select_target_modules(layers)
        if not targets:
            raise RuntimeError("No packed linear layers available for parameter growth (convert in packed .lqp mode).")

        shapes = {lname: (mod.out_features, mod.in_features) for lname, mod in targets.items()}
        entry = self.growth_bank.register_shard_metadata(
            kind=kind,
            name=name,
            target_shapes=shapes,
            rank=rank,
            alpha=alpha,
            delta_hidden=delta_hidden,
        )
        shard_id = entry["shard_id"]
        added = 0
        for lname, mod in targets.items():
            if kind == "lora_shard":
                added += mod.add_lora_shard(shard_id, rank, entry["alpha"])
            else:
                added += mod.add_neuron_expansion(shard_id, delta_hidden)

        sz = self._save_torch_shard(shard_id)
        summary = self.growth_bank.summary()
        return {
            "shard_id": shard_id,
            "kind": kind,
            "added_params": added,
            "layers_grown": len(targets),
            "storage_bytes": sz,
            **summary,
        }

    def freeze_active_shards(self) -> List[str]:
        frozen_ids: List[str] = []
        for entry in self.growth_bank.list_shards():
            if not entry.get("frozen", False):
                sid = entry["shard_id"]
                for mod in self.packed_modules.values():
                    mod.freeze_shard(sid)
                self.growth_bank.freeze_shard(sid)
                frozen_ids.append(sid)
        return frozen_ids

    def pack_frozen_shards_to_radix(self, base: Optional[int] = None, digits: int = 2) -> List[dict]:
        """Consolidate all frozen FP32 PyTorch shards into native Base-5 or Base-3 packed shards!"""
        import hashlib
        import torch

        use_base = int(base if base is not None else self.cfg.get("base", 5))
        if use_base not in (3, 5):
            raise ValueError(f"Unsupported radix base: {use_base}")

        packed_results: List[dict] = []
        for entry in self.growth_bank.list_shards():
            if not entry.get("frozen", False) or entry.get("packed_radix"):
                continue
            sid = entry["shard_id"]
            old_wfile = entry.get("weights_file")
            old_bytes = int(entry.get("storage_bytes", 0))
            packed_state = {}
            sq_err = 0.0
            sq_ref = 0.0
            for lname, mod in self.packed_modules.items():
                res = mod.pack_frozen_shard_in_place(sid, base=use_base, digits=digits)
                if res is not None:
                    sq_err += res.pop("sq_err")
                    sq_ref += res.pop("sq_ref")
                    packed_state[lname] = res
            if not packed_state:
                continue

            new_wfile = f"{sid}_b{use_base}d{digits}.lqg.pt"
            dst = self.growth_dir / new_wfile
            tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
            torch.save(packed_state, str(tmp))
            os.replace(tmp, dst)
            new_bytes = dst.stat().st_size
            # Clean up old FP32 .pt file once packed replacement is atomically committed
            if old_wfile and old_wfile != new_wfile:
                old_p = self.growth_dir / old_wfile
                if old_p.is_file():
                    try:
                        old_p.unlink()
                    except OSError:
                        pass

            h = hashlib.sha256(dst.read_bytes()).hexdigest().upper()
            entry["weights_file"] = new_wfile
            entry["storage_bytes"] = new_bytes
            entry["packed_base5"] = (use_base == 5)
            entry["packed_radix"] = {"base": use_base, "digits": digits}
            entry["frozen_sha256"] = h
            self.growth_bank._save_manifest()
            rel_l2 = math.sqrt(sq_err / sq_ref) if sq_ref > 0.0 else 0.0
            packed_results.append({
                "shard_id": sid,
                "base": use_base,
                "digits": digits,
                "old_bytes": old_bytes,
                "new_bytes": new_bytes,
                "compression_ratio": round(new_bytes / max(1, old_bytes), 3),
                "rel_l2": round(rel_l2, 5),
                "frozen_sha256": h,
            })
        return packed_results

    def _active_trainable_params(self):
        params = []
        active_ids = set()
        for mod in self.packed_modules.values():
            for blk in mod.growth_blocks:
                if not blk.frozen:
                    active_ids.add(blk.shard_id)
                    for p in blk.parameters():
                        if p.requires_grad:
                            params.append(p)
        return params, sorted(active_ids)

    def learn_local(
        self,
        prompt_text: str,
        target_text: str,
        steps: int = 4,
        lr: float = 0.05,
        trust_radius: float = 0.05,
    ) -> dict:
        """Lucy-style BACKPROP-FREE Local Learning strictly on active unfrozen grown parameters.

        How it works (zero global backward graph through the frozen Base-3/Base-5 transformer!):
          1. Runs a pure `torch.no_grad()` forward pass on `User: <prompt>\\nAssistant: <target>`,
             recording ONLY the local pre-synaptic input `x` and local post-synaptic residual
             at the top active grown layer(s) plus the output LM-head token error signal.
          2. Projects the local target-token residual back ONLY through the final output head
             (single local matrix multiply, NO multi-layer backprop!) to obtain a local
             predictive-coding error vector `e_local` at the top active grown shard(s).
          3. Applies Lucy's normalized three-factor local plasticity update
             `ΔW_out = η * (e_local ⊗ h_pre) / (||h_pre||^2 + eps)` with `trust_radius` clamping.
          4. Verifies target cross-entropy loss decreased; rolls back atomically otherwise!
        """
        import torch
        import torch.nn.functional as F

        params, active_ids = self._active_trainable_params()
        auto_grew = None
        if not params:
            auto_grew = self.grow_parameters(kind="lora_shard", rank=8, layers="top4", name="lucy_local")
            params, active_ids = self._active_trainable_params()

        in_emb = safe_get_input_embeddings(self.text_lm)
        inp_dev = in_emb.weight.device if (in_emb is not None and hasattr(in_emb, "weight")) else self.primary_device

        full_text = f"User: {prompt_text}\nAssistant: {target_text}"
        prefix_text = f"User: {prompt_text}\nAssistant:"
        full_ids = self.tokenizer(full_text, return_tensors="pt").input_ids.to(inp_dev)
        prefix_len = self.tokenizer(prefix_text, return_tensors="pt").input_ids.shape[1]
        if full_ids.shape[1] <= prefix_len:
            return {"status": "SKIPPED", "mode": "local_plasticity", "reason": "target_empty"}

        # Identify the top-most active grown modules that match model hidden dimension for local residual alignment
        lm_head = safe_get_output_embeddings(self.text_lm)
        hidden_dim = int(lm_head.weight.shape[1]) if (lm_head is not None and hasattr(lm_head, "weight")) else 0
        local_targets = []
        for lname, mod in self.packed_modules.items():
            if mod.out_features == hidden_dim:
                for blk in mod.growth_blocks:
                    if not blk.frozen:
                        local_targets.append((lname, mod, blk))
        if not local_targets:
            # Fallback to last active modules
            for lname, mod in list(self.packed_modules.items())[-4:]:
                for blk in mod.growth_blocks:
                    if not blk.frozen:
                        local_targets.append((lname, mod, blk))
        if not local_targets:
            return {"status": "NO_ACTIVE_SHARD", "mode": "local_plasticity"}

        snapshots = {sid: self.growth_dir / f"{sid}.pt" for sid in active_ids}
        captured_x: Dict[int, Any] = {}
        hooks = []

        def _make_hook(idx: int):
            def _hook(_mod, inp, _out):
                if inp and len(inp) > 0:
                    captured_x[idx] = inp[0].detach()
            return _hook

        for idx, (_lname, mod, _blk) in enumerate(local_targets):
            hooks.append(mod.register_forward_hook(_make_hook(idx)))

        attn_mask = torch.ones_like(full_ids)

        def _eval_target_nll() -> Tuple[float, Any]:
            with torch.no_grad():
                out = self.text_lm(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)
                logits = out.logits[:, :-1, :].float()
                targets = full_ids[:, 1:].to(logits.device)
                t_start = max(0, prefix_len - 1)
                loss = F.cross_entropy(
                    logits[:, t_start:, :].reshape(-1, logits.shape[-1]),
                    targets[:, t_start:].reshape(-1),
                )
                return float(loss.item()), logits

        loss_before = 0.0
        loss_after = 0.0
        try:
            loss_before, logits = _eval_target_nll()
            loss_after = loss_before
            t_start = max(0, prefix_len - 1)
            targets = full_ids[:, 1:].to(logits.device)

            for _ in range(max(1, steps)):
                with torch.no_grad():
                    # Local output-layer prediction error (probs - one_hot), zero global backprop!
                    probs = torch.softmax(logits[:, t_start:, :], dim=-1)
                    probs.scatter_add_(
                        -1,
                        targets[:, t_start:].unsqueeze(-1),
                        -torch.ones_like(targets[:, t_start:].unsqueeze(-1), dtype=probs.dtype),
                    )
                    # Local residual in hidden space: e_hidden = -(probs - y_onehot) @ W_lm_head
                    if lm_head is not None and hasattr(lm_head, "weight"):
                        w_head = lm_head.weight
                        e_hidden = -torch.matmul(probs.to(device=w_head.device, dtype=w_head.dtype), w_head).float()
                    else:
                        break

                    for idx, (_lname, mod, blk) in enumerate(local_targets):
                        x_in = captured_x.get(idx)
                        if x_in is None or mod.out_features != e_hidden.shape[-1]:
                            continue
                        x_seg = x_in[:, t_start : t_start + e_hidden.shape[1], :].to(device=mod.w_packed.device, dtype=torch.float32)
                        e_seg = e_hidden.to(device=mod.w_packed.device, dtype=torch.float32)
                        x_flat = x_seg.reshape(-1, mod.in_features)
                        e_flat = e_seg.reshape(-1, mod.out_features)

                        if hasattr(blk, "A") and hasattr(blk, "B"):
                            h = F.linear(x_flat, blk.A)  # (N, rank)
                            denom = float((h * h).sum().item()) * blk.scaling + 1e-6
                            dw_b = (lr / denom) * torch.matmul(e_flat.T, h)
                            dw_b.clamp_(-trust_radius, trust_radius)
                            blk.B.add_(dw_b)
                        elif hasattr(blk, "w_in") and hasattr(blk, "w_out"):
                            h = F.silu(F.linear(x_flat, blk.w_in))
                            denom = float((h * h).sum().item()) + 1e-6
                            dw_o = (lr / denom) * torch.matmul(e_flat.T, h)
                            dw_o.clamp_(-trust_radius, trust_radius)
                            blk.w_out.add_(dw_o)

                loss_after, logits = _eval_target_nll()

            if not math.isfinite(loss_after) or loss_after > loss_before + 1e-3:
                raise RuntimeError(f"Local plasticity rollback: loss {loss_before:.4f} -> {loss_after:.4f}")
        except Exception as exc:
            for sid, p in snapshots.items():
                if p.is_file():
                    state = torch.load(str(p), map_location="cpu", weights_only=True)
                    for lname, mod in self.packed_modules.items():
                        for blk in mod.growth_blocks:
                            if blk.shard_id == sid and lname in state:
                                blk.load_state_dict(state[lname])
            return {"status": "ROLLED_BACK", "mode": "local_plasticity", "error": str(exc)}
        finally:
            for hk in hooks:
                hk.remove()

        for sid in active_ids:
            sz = self._save_torch_shard(sid)
            self.growth_bank.update_shard_storage(sid, f"{sid}.pt", sz, train_steps_delta=steps)

        return {
            "status": "LOCAL_LEARNED",
            "mode": "local_plasticity",
            "active_shards": active_ids,
            "auto_grew": auto_grew["shard_id"] if auto_grew else None,
            "layers_updated": len(local_targets),
            "steps": steps,
            "loss_before": round(loss_before, 4),
            "loss_after": round(loss_after, 4),
        }

    def learn_online(
        self,
        prompt_text: str,
        target_text: str,
        steps: int = 6,
        lr: float = 3e-4,
    ) -> dict:
        """Train ONLY active unfrozen grown parameters on a new (prompt => target) association.

        Auto-grows a fresh shard if none is active, keeping frozen base weights & previous frozen
        shards 100% immutable!
        """
        import torch

        params, active_ids = self._active_trainable_params()
        auto_grew = None
        if not params:
            auto_grew = self.grow_parameters(kind="lora_shard", rank=8, layers="mlp", name="auto_learn")
            params, active_ids = self._active_trainable_params()

        in_emb = safe_get_input_embeddings(self.text_lm)
        inp_dev = in_emb.weight.device if (in_emb is not None and hasattr(in_emb, "weight")) else self.primary_device

        full_text = f"User: {prompt_text}\nAssistant: {target_text}"
        prefix_text = f"User: {prompt_text}\nAssistant:"
        full_ids = self.tokenizer(full_text, return_tensors="pt").input_ids.to(inp_dev)
        attn_mask = torch.ones_like(full_ids)
        prefix_len = self.tokenizer(prefix_text, return_tensors="pt").input_ids.shape[1]
        labels = full_ids.clone()
        labels[:, : min(prefix_len, full_ids.shape[1] - 1)] = -100

        # Snapshot active shard weights for atomic rollback on NaN/divergence
        snapshots = {sid: self.growth_dir / f"{sid}.pt" for sid in active_ids}
        opt = torch.optim.AdamW(params, lr=lr)

        loss_first = None
        loss_last = None
        self.text_lm.train()
        try:
            for _ in range(max(1, steps)):
                opt.zero_grad(set_to_none=True)
                out = self.text_lm(input_ids=full_ids, attention_mask=attn_mask, labels=labels, use_cache=False)
                loss = out.loss
                lv = float(loss.detach().item())
                if not math.isfinite(lv):
                    raise FloatingPointError(f"Non-finite online learning loss: {lv}")
                if loss_first is None:
                    loss_first = lv
                loss_last = lv
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
        except Exception as exc:
            # Rollback active shards cleanly from disk snapshot
            for sid, p in snapshots.items():
                if p.is_file():
                    state = torch.load(str(p), map_location="cpu", weights_only=True)
                    for lname, mod in self.packed_modules.items():
                        for blk in mod.growth_blocks:
                            if blk.shard_id == sid and lname in state:
                                blk.load_state_dict(state[lname])
            self.text_lm.eval()
            return {"status": "ROLLED_BACK", "error": str(exc)}
        finally:
            self.text_lm.eval()

        for sid in active_ids:
            sz = self._save_torch_shard(sid)
            self.growth_bank.update_shard_storage(sid, f"{sid}.pt", sz, train_steps_delta=steps)

        return {
            "status": "LEARNED",
            "active_shards": active_ids,
            "auto_grew": auto_grew["shard_id"] if auto_grew else None,
            "steps": steps,
            "loss_before": round(loss_first or 0.0, 4),
            "loss_after": round(loss_last or 0.0, 4),
        }

    def consolidate_memory(
        self,
        memory_bridge: ContinualMemoryBridge,
        steps_per_fact: int = 4,
        lr: float = 0.05,
        mode: str = "local",
    ) -> dict:
        pairs = memory_bridge.export_consolidation_pairs()
        if not pairs:
            return {"status": "EMPTY", "facts_consolidated": 0}
        results = []
        for prompt_t, target_t in pairs:
            if mode == "local":
                results.append(self.learn_local(prompt_t, target_t, steps=steps_per_fact, lr=lr))
            else:
                results.append(self.learn_online(prompt_t, target_t, steps=steps_per_fact, lr=lr))
        return {
            "status": "CONSOLIDATED",
            "mode": mode,
            "facts_consolidated": len(pairs),
            "results": results,
        }

    def sleep_consolidate(
        self,
        memory_bridge: ContinualMemoryBridge,
        steps_per_fact: int = 4,
        lr: float = 0.05,
        auto_pack: bool = True,
        pack_after_steps: int = 8,
        force_pack: bool = False,
        base: Optional[int] = None,
        digits: Optional[int] = None,
    ) -> dict:
        """Autonomous 'Sleep' Consolidation Cycle (Backprop-Free Lucy Plasticity -> Freeze -> Radix Pack).

        1. Collects unconsolidated facts from `ContinualMemoryBridge` (new or updated since last sleep).
        2. Auto-grows a fresh zero-init `lora_shard` if no active shard exists.
        3. Distills each pending fact into the active grown shard via Lucy's backprop-free `learn_local()`.
        4. Marks succeeded facts consolidated so future sleep cycles stay fast and incremental.
        5. When the active shard matures (`train_steps >= pack_after_steps`) or `force_pack=True`,
           freezes it (anti-forgetting seal) and packs it natively into Base-5 (4-bit) or Base-3 (2-bit)
           `.lqg.pt` blocks to reclaim RAM/VRAM headroom.
        6. Verifies the frozen Base-5/Base-3 seed archive SHA-256 is 100% untouched and records an
           atomic receipt in `memory/sleep_log.json`.
        """
        pending = memory_bridge.unconsolidated_facts()
        if not pending and not force_pack:
            return {
                "status": "IDLE",
                "facts_consolidated": 0,
                "facts_rolled_back": 0,
                "frozen_shards": [],
                "packed_shards": [],
                "seed_status": "SKIPPED_IDLE",
            }

        params, active_ids = self._active_trainable_params()
        auto_grew = None
        if pending and not params:
            auto_grew = self.grow_parameters(kind="lora_shard", rank=8, layers="top4", name="lucy_sleep")
            params, active_ids = self._active_trainable_params()

        active_sid = active_ids[-1] if active_ids else (auto_grew["shard_id"] if auto_grew else "unknown")
        consolidated_keys: List[str] = []
        rolled_back_keys: List[str] = []
        per_fact_results: List[dict] = []

        for fact in pending:
            prompt_t = f"What is {fact['key']}?"
            target_t = f"{fact['key']} is {fact['value']}."
            res = self.learn_local(prompt_t, target_t, steps=steps_per_fact, lr=lr)
            per_fact_results.append({"key": fact["key"], **res})
            if res.get("status") == "LOCAL_LEARNED":
                sid = (res.get("active_shards") or [active_sid])[-1]
                memory_bridge.mark_fact_consolidated(fact["key"], sid)
                consolidated_keys.append(fact["key"])
            else:
                rolled_back_keys.append(fact["key"])

        frozen_ids: List[str] = []
        packed_results: List[dict] = []
        should_pack = bool(force_pack)
        if not should_pack and auto_pack:
            for sh in self.growth_bank.list_shards():
                if not sh.get("frozen", False) and int(sh.get("train_steps", 0)) >= int(pack_after_steps):
                    should_pack = True
                    break

        if auto_pack and should_pack:
            frozen_ids = self.freeze_active_shards()
            use_base = int(base if base is not None else self.cfg.get("base", 5))
            use_digits = int(digits if digits is not None else (2 if use_base == 5 else 3))
            packed_results = self.pack_frozen_shards_to_radix(base=use_base, digits=use_digits)

        expected_sha = None
        for receipt_cand in (
            self.pkg_root / "weights" / "conversion_receipt.json",
            self.pkg_root / "conversion_receipt.json",
        ):
            if receipt_cand.is_file():
                try:
                    expected_sha = json.loads(receipt_cand.read_text(encoding="utf-8")).get("output_sha256")
                    if expected_sha:
                        break
                except (OSError, json.JSONDecodeError):
                    expected_sha = None
        seed_chk = verify_seed_integrity(self.weights_path, expected_sha256=expected_sha)
        growth_sum = self.growth_bank.summary()

        receipt = {
            "status": "SLEEP_CONSOLIDATED" if (consolidated_keys or packed_results or frozen_ids) else "NO_CHANGES",
            "facts_pending": len(pending),
            "facts_consolidated": len(consolidated_keys),
            "facts_rolled_back": len(rolled_back_keys),
            "consolidated_keys": consolidated_keys,
            "rolled_back_keys": rolled_back_keys,
            "auto_grew": auto_grew["shard_id"] if auto_grew else None,
            "frozen_shards": frozen_ids,
            "packed_shards": packed_results,
            "seed_status": seed_chk.get("status", "UNKNOWN"),
            "seed_sha256": seed_chk.get("actual_sha256"),
            "total_grown_params": growth_sum["total_grown_params"],
            "active_shards": growth_sum["active_shard_count"],
            "frozen_shard_count": growth_sum["frozen_shard_count"],
        }
        memory_bridge.record_sleep_cycle(receipt)
        return receipt


    def generate_reply(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 256,
    ) -> Tuple[str, dict]:
        """Run autoregressive greedy generation inside a SINGLE torch.inference_mode() block."""
        import torch

        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            lines = [f"{m['role'].capitalize()}: {m['content']}" for m in messages]
            lines.append("Assistant:")
            prompt_text = "\n".join(lines)

        in_emb = safe_get_input_embeddings(self.text_lm)
        inp_dev = in_emb.weight.device if (in_emb is not None and hasattr(in_emb, "weight")) else self.primary_device

        enc = self.tokenizer(prompt_text, return_tensors="pt")
        input_ids = enc.input_ids.to(inp_dev)
        if input_ids.shape[1] > self.context_len:
            input_ids = input_ids[:, -self.context_len :]

        eos_ids = set()
        raw_eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(raw_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in raw_eos if x is not None)
        elif raw_eos is not None:
            eos_ids.add(int(raw_eos))
        for tok_str in ("<|im_end|>", "<|endoftext|>", "<eos>"):
            try:
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    eos_ids.add(tid)
            except Exception:
                pass

        generated: List[int] = []
        t0 = time.perf_counter()

        # Unified outer torch.inference_mode() routed through self.text_lm (safe for Omni/multimodal & CUDA Graphs!)
        with torch.inference_mode():
            attn_mask = torch.ones_like(input_ids)
            out = self.text_lm(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
            past_key_values = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True).to(inp_dev)
            tok_id = int(next_tok.item())
            t_decode_start = time.perf_counter()

            for _ in range(max_new_tokens):
                if tok_id in eos_ids:
                    break
                generated.append(tok_id)
                attn_mask = torch.cat(
                    [attn_mask, torch.ones((attn_mask.shape[0], 1), dtype=attn_mask.dtype, device=inp_dev)],
                    dim=1,
                )
                out = self.text_lm(
                    input_ids=next_tok,
                    attention_mask=attn_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = out.past_key_values
                next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True).to(inp_dev)
                tok_id = int(next_tok.item())

        t_end = time.perf_counter()
        decode_s = max(1e-6, t_end - t_decode_start)
        reply = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        growth_sum = self.growth_bank.summary()
        stats = {
            "prompt_tokens": int(input_ids.shape[1]),
            "generated_tokens": len(generated),
            "decode_tok_s": round(len(generated) / decode_s, 2),
            "total_sec": round(t_end - t0, 3),
            "base_params": growth_sum["base_param_count"],
            "grown_params": growth_sum["total_grown_params"],
            "active_shards": growth_sum["active_shard_count"],
            "frozen_shards": growth_sum["frozen_shard_count"],
        }
        return reply, stats


def diagnose_loaded_model_vs_reference(
    pkg_root: str | Path,
    orig_model_dir: str | Path,
    device_target: str = "ram",
    prompt: str = "The capital of France is Paris, and the capital of Japan is Tokyo.",
) -> dict:
    """Compare a loaded StudioLiveModel directly against the original HuggingFace checkpoint.

    Audits:
      1. Every non-persistent / persistent buffer (RoPE freqs_cos, freqs_sin, inv_freq, masks)
      2. Every non-packed parameter (embeddings, norms, lm_head, biases)
      3. Final logits, top-1 agreement, and teacher-forced cross-entropy / PPL on the test prompt.
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    orig_path = Path(orig_model_dir).resolve()
    use_remote = _config_has_auto_map(orig_path)

    live = StudioLiveModel(pkg_root, device_target=device_target)
    dev = live.primary_device

    orig_dtype = torch.float32 if dev.type != "cuda" else torch.bfloat16
    orig_model = AutoModelForCausalLM.from_pretrained(
        str(orig_path),
        torch_dtype=orig_dtype,
        local_files_only=True,
        trust_remote_code=use_remote,
    ).to(dev)
    orig_model.eval()

    # 1. Buffer audit (catches RoPE freqs_cos / freqs_sin / inv_freq / mask drift immediately!)
    live_bufs = dict(live.model.named_buffers())
    orig_bufs = dict(orig_model.named_buffers())
    buffer_mismatches: List[dict] = []
    buffers_checked = 0
    for bname, obuf in orig_bufs.items():
        lbuf = live_bufs.get(bname)
        if lbuf is None:
            buffer_mismatches.append({"name": bname, "issue": "MISSING_IN_LIVE"})
            continue
        if tuple(lbuf.shape) != tuple(obuf.shape):
            buffer_mismatches.append({"name": bname, "issue": f"SHAPE {tuple(lbuf.shape)} vs {tuple(obuf.shape)}"})
            continue
        diff = float((lbuf.detach().float().cpu() - obuf.detach().float().cpu()).abs().max().item()) if obuf.numel() else 0.0
        buffers_checked += 1
        if diff > 1e-3:
            buffer_mismatches.append({"name": bname, "max_abs_diff": diff})

    # 2. Raw parameter audit (embed_tokens, norms, lm_head, biases)
    live_params = dict(live.model.named_parameters())
    param_mismatches: List[dict] = []
    params_checked = 0
    for pname, oparam in orig_model.named_parameters():
        lparam = live_params.get(pname)
        if lparam is None:
            continue
        diff = float((lparam.detach().float().cpu() - oparam.detach().float().cpu()).abs().max().item()) if oparam.numel() else 0.0
        params_checked += 1
        if diff > 1e-2:
            param_mismatches.append({"name": pname, "max_abs_diff": diff})

    # 3. Logit + Perplexity comparison on identical token IDs
    enc = live.tokenizer(prompt, return_tensors="pt")
    input_ids = enc.input_ids.to(dev)
    orig_text_lm, _ = resolve_text_lm(orig_model)
    with torch.inference_mode():
        out_orig = orig_text_lm(input_ids=input_ids, use_cache=False).logits.float()
        out_live = live.text_lm(input_ids=input_ids, use_cache=False).logits.float()

    logit_max_diff = float((out_orig - out_live).abs().max().item())
    logit_mean_diff = float((out_orig - out_live).abs().mean().item())
    top1_agree = float((out_orig.argmax(dim=-1) == out_live.argmax(dim=-1)).float().mean().item())

    if input_ids.shape[1] >= 2:
        targets = input_ids[:, 1:].reshape(-1)
        loss_orig = float(F.cross_entropy(out_orig[:, :-1, :].reshape(-1, out_orig.shape[-1]), targets).item())
        loss_live = float(F.cross_entropy(out_live[:, :-1, :].reshape(-1, out_live.shape[-1]), targets).item())
        ppl_orig = math.exp(min(loss_orig, 20.0))
        ppl_live = math.exp(min(loss_live, 20.0))
    else:
        loss_orig = loss_live = ppl_orig = ppl_live = 0.0

    return {
        "buffers_checked": buffers_checked,
        "buffer_mismatches": buffer_mismatches,
        "params_checked": params_checked,
        "param_mismatches": param_mismatches,
        "load_diagnostics": getattr(live, "load_diagnostics", {}),
        "prompt_tokens": int(input_ids.shape[1]),
        "logit_max_abs_diff": round(logit_max_diff, 5),
        "logit_mean_abs_diff": round(logit_mean_diff, 5),
        "top1_token_agreement": round(top1_agree, 4),
        "orig_ppl": round(ppl_orig, 3),
        "live_ppl": round(ppl_live, 3),
    }

