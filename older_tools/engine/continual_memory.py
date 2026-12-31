"""
continual_memory.py — Persistent Parameter Growth Bank & Lucy Continual-Learning Bridge.
License: PolyForm Noncommercial License 1.0.0

Core principle:
  Compressing a base model into Base-3 or Base-5 (.lqp/.lqs) is NOT just about shrinking
  an immutable checkpoint — it reclaims RAM and VRAM headroom so the model can GROW NEW
  PARAMETERS over time without overwriting or corrupting its frozen compressed core.

Provides two tightly integrated, zero-dependency subsystems (lazy-PyTorch safe):
  1. ParameterGrowthBank:
     - Manages stackable, function-preserving growth shards under <pkg>/growth/:
         * lora_shard:       dW = (alpha / r) * (B @ A), with B zero-initialized at birth
                             so f_grown(x) == f_base(x) identically (0.00e+00 perturbation).
         * neuron_expansion: Adds delta_H brand-new hidden neurons (W_in, W_out) with W_out
                             zero-initialized at birth (function-preserving width growth).
     - Supports freeze_shard() for anti-forgetting stacking: learned shards are locked with
       SHA-256 checksums so subsequent learning grows a new shard on top.
     - Supports pack_shard_base5() to compress mature frozen shards into Base-5 G=128 nibbles,
       reclaiming RAM/VRAM headroom for continuous long-horizon growth.
     - Includes a pure-Python float32 evaluator + online delta update step so parameter growth,
       zero-init birth, selective shard training, freezing, rollback, and disk reload parity
       can be mathematically verified even without PyTorch installed.

  2. ContinualMemoryBridge:
     - Preserves Lucy's episodic/semantic continual learning under <pkg>/memory/.
     - Atomic fsync + os.replace persistence with .bak rollback snapshots.
     - Transactional neighbor-regression guard with skip_idx (Lucy-R22 v2.3.2 invariant):
       updating fact idx skips idx itself when checking sibling retention so valid updates
       succeed while any unexpected regression triggers an atomic rollback.
     - Optional live Lucy-R22 ColonyMemory + JEPACommitLoop bridge (--lucy-dir) without ever
       touching firmware22.py.
     - Exports (prompt, target) consolidation pairs so episodic memory can be distilled into
       newly grown parameters (/consolidate).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


GROWTH_SCHEMA_VERSION = "1.0.0"
MEMORY_SCHEMA_VERSION = "1.0.0"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    data = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def _tokenize_simple(text: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    for ch in text.lower():
        if ch.isalnum() or ch in ("_", "-"):
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur))
                cur = []
    if cur:
        out.append("".join(cur))
    return out


# ===========================================================================
# 1. ParameterGrowthBank — True Stackable Parameter Growth
# ===========================================================================

class ParameterGrowthBank:
    """Persistent manager for stackable parameter growth shards on top of a frozen base model.

    Directory layout:
      <growth_dir>/
        growth_manifest.json          # Atomic index of base params, shards, frozen checksums
        shard_0001_<name>.json        # Pure-Python portable shard weights (when stdlib/small)
        shard_0001_<name>.pt          # PyTorch tensor checkpoint (when running live PyTorch)
    """

    def __init__(
        self,
        growth_dir: str | Path,
        base_param_count: int = 0,
        base_orig_bytes: int = 0,
        base_packed_bytes: int = 0,
    ) -> None:
        self.growth_dir = Path(growth_dir)
        self.growth_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.growth_dir / "growth_manifest.json"
        self.manifest: dict = self._load_or_init_manifest(
            base_param_count=base_param_count,
            base_orig_bytes=base_orig_bytes,
            base_packed_bytes=base_packed_bytes,
        )

    def _load_or_init_manifest(
        self,
        base_param_count: int,
        base_orig_bytes: int,
        base_packed_bytes: int,
    ) -> dict:
        if self.manifest_path.is_file():
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if base_param_count > 0 and data.get("base_param_count", 0) == 0:
                data["base_param_count"] = int(base_param_count)
            if base_orig_bytes > 0 and data.get("base_orig_bytes", 0) == 0:
                data["base_orig_bytes"] = int(base_orig_bytes)
            if base_packed_bytes > 0 and data.get("base_packed_bytes", 0) == 0:
                data["base_packed_bytes"] = int(base_packed_bytes)
            return data

        freed_bytes = max(0, int(base_orig_bytes) - int(base_packed_bytes))
        manifest = {
            "schema_version": GROWTH_SCHEMA_VERSION,
            "created_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "base_param_count": int(base_param_count),
            "base_orig_bytes": int(base_orig_bytes),
            "base_packed_bytes": int(base_packed_bytes),
            "freed_headroom_bytes": freed_bytes,
            "next_shard_num": 1,
            "shards": [],
        }
        _write_json_atomic(self.manifest_path, manifest)
        return manifest

    def _save_manifest(self) -> None:
        self.manifest["updated_utc"] = _utc_now()
        _write_json_atomic(self.manifest_path, self.manifest)

    def summary(self) -> dict:
        base_p = int(self.manifest.get("base_param_count", 0))
        shards = self.manifest.get("shards", [])
        total_grown = sum(int(s.get("param_count", 0)) for s in shards)
        active_grown = sum(int(s.get("param_count", 0)) for s in shards if not s.get("frozen", False))
        frozen_grown = total_grown - active_grown
        grown_bytes = sum(int(s.get("storage_bytes", 0)) for s in shards)
        freed_bytes = int(self.manifest.get("freed_headroom_bytes", 0))
        growth_pct = (100.0 * total_grown / base_p) if base_p > 0 else 0.0
        return {
            "base_param_count": base_p,
            "total_grown_params": total_grown,
            "active_trainable_params": active_grown,
            "frozen_grown_params": frozen_grown,
            "total_effective_params": base_p + total_grown,
            "growth_pct_of_base": round(growth_pct, 4),
            "shard_count": len(shards),
            "active_shard_count": sum(1 for s in shards if not s.get("frozen", False)),
            "frozen_shard_count": sum(1 for s in shards if s.get("frozen", False)),
            "grown_storage_bytes": grown_bytes,
            "freed_headroom_bytes": freed_bytes,
            "remaining_headroom_bytes": max(0, freed_bytes - grown_bytes),
            "shards": list(shards),
        }

    def list_shards(self) -> List[dict]:
        return list(self.manifest.get("shards", []))

    def get_shard(self, shard_id: str) -> Optional[dict]:
        for s in self.manifest.get("shards", []):
            if s["shard_id"] == shard_id:
                return s
        return None

    def register_shard_metadata(
        self,
        kind: str,
        name: str,
        target_shapes: Dict[str, Tuple[int, int]],
        rank: int = 8,
        alpha: Optional[float] = None,
        delta_hidden: int = 0,
        weights_file: Optional[str] = None,
        storage_bytes: int = 0,
        seed: int = 42,
    ) -> dict:
        if kind not in ("lora_shard", "neuron_expansion"):
            raise ValueError(f"Unsupported growth shard kind: {kind!r}")
        if not target_shapes:
            raise ValueError("Cannot grow a shard with zero target layers.")

        num = int(self.manifest.get("next_shard_num", 1))
        safe_name = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in (name or kind))[:32] or kind
        shard_id = f"shard_{num:04d}_{safe_name}"

        param_count = 0
        layer_meta: Dict[str, dict] = {}
        for lname, (m_out, k_in) in target_shapes.items():
            if kind == "lora_shard":
                if rank <= 0:
                    raise ValueError(f"rank must be > 0, got {rank}")
                pc = int(rank) * (int(m_out) + int(k_in))
                layer_meta[lname] = {"M": int(m_out), "K": int(k_in), "rank": int(rank), "params": pc}
            else:
                if delta_hidden <= 0:
                    raise ValueError(f"delta_hidden must be > 0, got {delta_hidden}")
                pc = int(delta_hidden) * (int(m_out) + int(k_in))
                layer_meta[lname] = {"M": int(m_out), "K": int(k_in), "delta_hidden": int(delta_hidden), "params": pc}
            param_count += pc

        eff_alpha = float(alpha if alpha is not None else (rank * 2.0 if kind == "lora_shard" else 1.0))
        entry = {
            "shard_id": shard_id,
            "name": name or safe_name,
            "kind": kind,
            "rank": int(rank) if kind == "lora_shard" else 0,
            "alpha": eff_alpha,
            "delta_hidden": int(delta_hidden) if kind == "neuron_expansion" else 0,
            "seed": int(seed),
            "param_count": param_count,
            "layer_count": len(layer_meta),
            "layers": layer_meta,
            "weights_file": weights_file,
            "storage_bytes": int(storage_bytes),
            "packed_base5": False,
            "frozen": False,
            "frozen_sha256": None,
            "train_steps": 0,
            "created_utc": _utc_now(),
            "updated_utc": _utc_now(),
        }
        self.manifest["next_shard_num"] = num + 1
        self.manifest.setdefault("shards", []).append(entry)
        self._save_manifest()
        return entry

    def grow_portable_shard(
        self,
        target_shapes: Dict[str, Tuple[int, int]],
        kind: str = "lora_shard",
        rank: int = 4,
        delta_hidden: int = 8,
        alpha: Optional[float] = None,
        name: str = "growth",
        seed: Optional[int] = None,
        init_std: float = 0.05,
    ) -> dict:
        """Allocate and persist a pure-Python portable growth shard (zero-init output -> exact
        function preservation at birth). Works everywhere with zero optional dependencies."""
        use_seed = int(seed if seed is not None else (1000 + int(self.manifest.get("next_shard_num", 1))))
        rng = random.Random(use_seed)

        num = int(self.manifest.get("next_shard_num", 1))
        safe_name = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in (name or kind))[:32] or kind
        shard_id = f"shard_{num:04d}_{safe_name}"
        w_filename = f"{shard_id}.json"
        w_path = self.growth_dir / w_filename

        tensors_payload: Dict[str, dict] = {}
        for lname, (m_out, k_in) in target_shapes.items():
            if kind == "lora_shard":
                # A: (rank, K) small seeded Gaussian; B: (M, rank) EXACT ZEROS -> zero perturbation at birth
                A = [[round(rng.gauss(0.0, init_std), 6) for _ in range(k_in)] for _ in range(rank)]
                B = [[0.0 for _ in range(rank)] for _ in range(m_out)]
                tensors_payload[lname] = {"kind": "lora_shard", "M": m_out, "K": k_in, "rank": rank, "A": A, "B": B}
            elif kind == "neuron_expansion":
                # W_in: (delta_H, K) small seeded Gaussian; W_out: (M, delta_H) EXACT ZEROS
                w_in = [[round(rng.gauss(0.0, init_std), 6) for _ in range(k_in)] for _ in range(delta_hidden)]
                w_out = [[0.0 for _ in range(delta_hidden)] for _ in range(m_out)]
                tensors_payload[lname] = {
                    "kind": "neuron_expansion",
                    "M": m_out,
                    "K": k_in,
                    "delta_hidden": delta_hidden,
                    "W_in": w_in,
                    "W_out": w_out,
                }
            else:
                raise ValueError(f"Unsupported growth kind: {kind!r}")

        payload = {
            "schema_version": GROWTH_SCHEMA_VERSION,
            "shard_id": shard_id,
            "kind": kind,
            "packed_base5": False,
            "tensors": tensors_payload,
        }
        _write_json_atomic(w_path, payload)
        sz = w_path.stat().st_size

        return self.register_shard_metadata(
            kind=kind,
            name=name,
            target_shapes=target_shapes,
            rank=rank,
            alpha=alpha,
            delta_hidden=delta_hidden,
            weights_file=w_filename,
            storage_bytes=sz,
            seed=use_seed,
        )

    def load_portable_shard_weights(self, shard_id: str) -> dict:
        entry = self.get_shard(shard_id)
        if entry is None:
            raise KeyError(f"Unknown growth shard: {shard_id}")
        wfile = entry.get("weights_file")
        if not wfile:
            raise FileNotFoundError(f"Shard {shard_id} has no weights_file")
        path = self.growth_dir / wfile
        return json.loads(path.read_text(encoding="utf-8"))

    def save_portable_shard_weights(self, shard_id: str, payload: dict) -> int:
        entry = self.get_shard(shard_id)
        if entry is None:
            raise KeyError(f"Unknown growth shard: {shard_id}")
        if entry.get("frozen", False):
            raise PermissionError(f"Refusing write to frozen growth shard {shard_id} (anti-forgetting guard).")
        wfile = entry.get("weights_file")
        if not wfile:
            wfile = f"{shard_id}.json"
            entry["weights_file"] = wfile
        path = self.growth_dir / wfile
        _write_json_atomic(path, payload)
        sz = path.stat().st_size
        entry["storage_bytes"] = sz
        entry["updated_utc"] = _utc_now()
        self._save_manifest()
        return sz

    def update_shard_storage(self, shard_id: str, weights_file: str, storage_bytes: int, train_steps_delta: int = 0) -> None:
        entry = self.get_shard(shard_id)
        if entry is None:
            raise KeyError(f"Unknown growth shard: {shard_id}")
        if entry.get("frozen", False) and train_steps_delta > 0:
            raise PermissionError(f"Shard {shard_id} is frozen.")
        entry["weights_file"] = weights_file
        entry["storage_bytes"] = int(storage_bytes)
        entry["train_steps"] = int(entry.get("train_steps", 0)) + int(train_steps_delta)
        entry["updated_utc"] = _utc_now()
        self._save_manifest()

    def freeze_shard(self, shard_id: str) -> dict:
        """Lock a learned shard with a SHA-256 integrity seal so future learning cannot overwrite it."""
        entry = self.get_shard(shard_id)
        if entry is None:
            raise KeyError(f"Unknown growth shard: {shard_id}")
        wfile = entry.get("weights_file")
        sha = None
        if wfile and (self.growth_dir / wfile).is_file():
            sha = _sha256_file(self.growth_dir / wfile)
        entry["frozen"] = True
        entry["frozen_sha256"] = sha
        entry["updated_utc"] = _utc_now()
        self._save_manifest()
        return entry

    def verify_frozen_shards(self) -> Tuple[bool, List[str]]:
        """Verify every frozen shard's on-disk SHA-256 matches its sealed manifest hash."""
        errors: List[str] = []
        for s in self.manifest.get("shards", []):
            if not s.get("frozen", False):
                continue
            expected = s.get("frozen_sha256")
            wfile = s.get("weights_file")
            if expected and wfile:
                p = self.growth_dir / wfile
                if not p.is_file():
                    errors.append(f"Missing frozen shard file: {wfile}")
                else:
                    actual = _sha256_file(p)
                    if actual != expected:
                        errors.append(f"Frozen shard {s['shard_id']} hash mismatch: {actual} != {expected}")
        return (len(errors) == 0), errors

    def rollback_shard(self, shard_id: Optional[str] = None) -> Optional[dict]:
        """Atomically remove an unfrozen shard (defaults to the most recent shard)."""
        shards = self.manifest.get("shards", [])
        if not shards:
            return None
        target_idx = len(shards) - 1
        if shard_id is not None:
            found = [i for i, s in enumerate(shards) if s["shard_id"] == shard_id]
            if not found:
                raise KeyError(f"Unknown shard_id: {shard_id}")
            target_idx = found[0]
        entry = shards[target_idx]
        if entry.get("frozen", False):
            raise PermissionError(f"Cannot rollback frozen shard {entry['shard_id']}.")
        shards.pop(target_idx)
        wfile = entry.get("weights_file")
        if wfile:
            p = self.growth_dir / wfile
            if p.is_file():
                try:
                    p.unlink()
                except OSError:
                    pass
        self._save_manifest()
        return entry

    def evaluate_portable_layer_delta(self, layer_name: str, x_vec: Sequence[float]) -> List[float]:
        """Pure-Python exact evaluation of all portable growth shards targeting `layer_name`.

        Returns the summed delta vector Δy of length M to be added onto base_y.
        """
        out: Optional[List[float]] = None
        for entry in self.manifest.get("shards", []):
            if layer_name not in entry.get("layers", {}):
                continue
            wfile = entry.get("weights_file")
            if not wfile or not wfile.endswith(".json"):
                continue
            payload = self.load_portable_shard_weights(entry["shard_id"])
            t = payload.get("tensors", {}).get(layer_name)
            if t is None:
                continue
            m_out = int(t["M"])
            if out is None:
                out = [0.0] * m_out
            if t["kind"] == "lora_shard":
                rank = int(t["rank"])
                scale = float(entry.get("alpha", rank)) / float(max(1, rank))
                A = t["A"]
                B = t["B"]
                # h = A @ x  (length rank)
                h = [sum(A[r][k] * x_vec[k] for k in range(len(x_vec))) for r in range(rank)]
                for m in range(m_out):
                    out[m] += scale * sum(B[m][r] * h[r] for r in range(rank))
            elif t["kind"] == "neuron_expansion":
                dh = int(t["delta_hidden"])
                w_in = t["W_in"]
                w_out = t["W_out"]
                # SiLU hidden activation: z * sigmoid(z)
                h = []
                for j in range(dh):
                    z = sum(w_in[j][k] * x_vec[k] for k in range(len(x_vec)))
                    sig = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
                    h.append(z * sig)
                for m in range(m_out):
                    out[m] += sum(w_out[m][j] * h[j] for j in range(dh))
        return out if out is not None else []

    def train_portable_layer_step(
        self,
        shard_id: str,
        layer_name: str,
        x_vec: Sequence[float],
        base_y: Sequence[float],
        target_y: Sequence[float],
        lr: float = 0.05,
    ) -> dict:
        """Run one exact MSE gradient descent step strictly on unfrozen `shard_id` for `layer_name`.

        Frozen base weights AND all other shards remain 100% untouched.
        Returns {'loss_before', 'loss_after', 'shard_id'}.
        """
        entry = self.get_shard(shard_id)
        if entry is None:
            raise KeyError(f"Unknown shard_id: {shard_id}")
        if entry.get("frozen", False):
            raise PermissionError(f"Shard {shard_id} is frozen; grow a new shard to continue learning.")

        payload = self.load_portable_shard_weights(shard_id)
        t = payload["tensors"][layer_name]
        m_out = int(t["M"])
        k_in = int(t["K"])

        # Compute total current prediction including ALL shards (frozen + active)
        delta_all = self.evaluate_portable_layer_delta(layer_name, x_vec)
        pred_before = [base_y[m] + (delta_all[m] if delta_all else 0.0) for m in range(m_out)]
        err = [pred_before[m] - target_y[m] for m in range(m_out)]
        loss_before = sum(e * e for e in err) / max(1, m_out)

        if t["kind"] == "lora_shard":
            rank = int(t["rank"])
            scale = float(entry.get("alpha", rank)) / float(max(1, rank))
            A = t["A"]
            B = t["B"]
            h = [sum(A[r][k] * x_vec[k] for k in range(k_in)) for r in range(rank)]
            # dL/dy_m = (2 / M) * err[m]
            g_y = [(2.0 / max(1, m_out)) * err[m] * scale for m in range(m_out)]
            # Snapshot old B for A gradient
            g_h = [sum(B[m][r] * g_y[m] for m in range(m_out)) for r in range(rank)]
            # Update B and A
            for m in range(m_out):
                gm = g_y[m]
                row_b = B[m]
                for r in range(rank):
                    row_b[r] -= lr * gm * h[r]
            for r in range(rank):
                gr = g_h[r]
                row_a = A[r]
                for k in range(k_in):
                    row_a[k] -= lr * gr * x_vec[k]
        elif t["kind"] == "neuron_expansion":
            dh = int(t["delta_hidden"])
            w_in = t["W_in"]
            w_out = t["W_out"]
            z_list = [sum(w_in[j][k] * x_vec[k] for k in range(k_in)) for j in range(dh)]
            sig_list = [1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z)))) for z in z_list]
            h_list = [z_list[j] * sig_list[j] for j in range(dh)]
            g_y = [(2.0 / max(1, m_out)) * err[m] for m in range(m_out)]
            g_h = [sum(w_out[m][j] * g_y[m] for m in range(m_out)) for j in range(dh)]
            for m in range(m_out):
                gm = g_y[m]
                row_o = w_out[m]
                for j in range(dh):
                    row_o[j] -= lr * gm * h_list[j]
            for j in range(dh):
                # d(SiLU(z))/dz = sig * (1 + z * (1 - sig))
                dsilu = sig_list[j] * (1.0 + z_list[j] * (1.0 - sig_list[j]))
                gz = g_h[j] * dsilu
                row_i = w_in[j]
                for k in range(k_in):
                    row_i[k] -= lr * gz * x_vec[k]

        self.save_portable_shard_weights(shard_id, payload)
        entry["train_steps"] = int(entry.get("train_steps", 0)) + 1
        self._save_manifest()

        delta_after = self.evaluate_portable_layer_delta(layer_name, x_vec)
        pred_after = [base_y[m] + (delta_after[m] if delta_after else 0.0) for m in range(m_out)]
        loss_after = sum((pred_after[m] - target_y[m]) ** 2 for m in range(m_out)) / max(1, m_out)
        return {
            "shard_id": shard_id,
            "loss_before": loss_before,
            "loss_after": loss_after,
            "train_steps": entry["train_steps"],
        }

    def train_local_plasticity_step(
        self,
        shard_id: str,
        layer_name: str,
        x_vec: Sequence[float],
        base_y: Sequence[float],
        target_y: Sequence[float],
        lr: float = 0.25,
        trust_radius: float = 0.5,
    ) -> dict:
        """Lucy-style BACKPROP-FREE three-factor local plasticity update on an unfrozen growth shard.

        No global gradient graph is needed:
          1. Forward local pre-synaptic activity `h = A @ x` (or `SiLU(W_in @ x)` for new neurons).
          2. Compute local post-synaptic prediction residual `e = target_y - y_pred` (predictive coding error).
          3. Apply normalized three-factor local Hebbian/Delta rule strictly to the local output
             projection (`B` or `W_out`): `ΔW_out = η * (e ⊗ h) / (||h||^2 + eps)` clamped to
             `trust_radius`, plus gentle Oja-normalized input-feature alignment on `A` / `W_in`.
          4. Verify local error decreased; otherwise atomically roll back the shard update!
        """
        entry = self.get_shard(shard_id)
        if entry is None:
            raise KeyError(f"Unknown shard_id: {shard_id}")
        if entry.get("frozen", False):
            raise PermissionError(f"Shard {shard_id} is frozen; grow a new shard to continue local learning.")

        payload = self.load_portable_shard_weights(shard_id)
        snapshot = json.loads(json.dumps(payload))
        t = payload["tensors"][layer_name]
        m_out = int(t["M"])
        k_in = int(t["K"])

        delta_before = self.evaluate_portable_layer_delta(layer_name, x_vec)
        pred_before = [base_y[m] + (delta_before[m] if delta_before else 0.0) for m in range(m_out)]
        residual = [target_y[m] - pred_before[m] for m in range(m_out)]
        err_before = sum(r * r for r in residual) / max(1, m_out)

        eps = 1e-6
        if t["kind"] == "lora_shard":
            rank = int(t["rank"])
            scale = float(entry.get("alpha", rank)) / float(max(1, rank))
            A = t["A"]
            B = t["B"]
            h = [sum(A[r][k] * x_vec[k] for k in range(k_in)) for r in range(rank)]
            h_norm2 = sum(v * v for v in h)
            # If pre-synaptic activity is near zero, gently recruit A along x_vec via Oja local rule
            if h_norm2 < 1e-8:
                x_norm = math.sqrt(sum(v * v for v in x_vec) + eps)
                for r in range(rank):
                    sign = 1.0 if (r % 2 == 0) else -1.0
                    for k in range(k_in):
                        A[r][k] += 0.05 * sign * (x_vec[k] / x_norm)
                h = [sum(A[r][k] * x_vec[k] for k in range(k_in)) for r in range(rank)]
                h_norm2 = sum(v * v for v in h)
            denom = max(eps, scale * h_norm2)
            for m in range(m_out):
                em = residual[m]
                row_b = B[m]
                for r in range(rank):
                    dw = lr * em * h[r] / denom
                    if dw > trust_radius:
                        dw = trust_radius
                    elif dw < -trust_radius:
                        dw = -trust_radius
                    row_b[r] += dw
        elif t["kind"] == "neuron_expansion":
            dh = int(t["delta_hidden"])
            w_in = t["W_in"]
            w_out = t["W_out"]

            def _compute_silu_h() -> List[float]:
                vals: List[float] = []
                for j in range(dh):
                    z = sum(w_in[j][k] * x_vec[k] for k in range(k_in))
                    sig = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, z))))
                    vals.append(z * sig)
                return vals

            h = _compute_silu_h()
            h_norm2 = sum(v * v for v in h)
            if h_norm2 < 1e-8:
                x_norm = math.sqrt(sum(v * v for v in x_vec) + eps)
                for j in range(dh):
                    for k in range(k_in):
                        w_in[j][k] += 0.1 * (x_vec[k] / x_norm)
                h = _compute_silu_h()
                h_norm2 = sum(v * v for v in h)
            denom = max(eps, h_norm2)
            for m in range(m_out):
                em = residual[m]
                row_o = w_out[m]
                for j in range(dh):
                    dw = lr * em * h[j] / denom
                    if dw > trust_radius:
                        dw = trust_radius
                    elif dw < -trust_radius:
                        dw = -trust_radius
                    row_o[j] += dw

        self.save_portable_shard_weights(shard_id, payload)
        delta_after = self.evaluate_portable_layer_delta(layer_name, x_vec)
        pred_after = [base_y[m] + (delta_after[m] if delta_after else 0.0) for m in range(m_out)]
        err_after = sum((target_y[m] - pred_after[m]) ** 2 for m in range(m_out)) / max(1, m_out)

        if not math.isfinite(err_after) or err_after > err_before + 1e-12:
            self.save_portable_shard_weights(shard_id, snapshot)
            return {
                "status": "ROLLED_BACK",
                "mode": "local_plasticity",
                "shard_id": shard_id,
                "loss_before": err_before,
                "loss_after": err_after,
            }

        entry["train_steps"] = int(entry.get("train_steps", 0)) + 1
        self._save_manifest()
        return {
            "status": "LOCAL_COMMITTED",
            "mode": "local_plasticity",
            "shard_id": shard_id,
            "loss_before": err_before,
            "loss_after": err_after,
            "train_steps": entry["train_steps"],
        }

    def pack_frozen_shard_to_radix(self, shard_id: str, base: int = 5, digits: int = 2) -> dict:
        """Consolidate a frozen portable growth shard into balanced Base-5 or Base-3 integer digits.

        Matches the exact balanced radix math of the Base-5 / Base-3 seed:
          max_q = (base**digits - 1) // 2
          scale_r = max(|row|) / max_q
          w_hat = q_int * scale_r, with q_int in [-max_q, +max_q]
        So mature grown parameters stay natively Base-5 or Base-3 alongside the frozen seed!
        """
        if base not in (3, 5):
            raise ValueError(f"Unsupported radix base {base}; expected 3 or 5.")
        if digits < 1 or digits > 4:
            raise ValueError(f"Unsupported digits {digits}; expected 1..4.")
        entry = self.get_shard(shard_id)
        if entry is None:
            raise KeyError(f"Unknown shard_id: {shard_id}")
        if not entry.get("frozen", False):
            raise PermissionError(f"Freeze shard {shard_id} first before consolidating into Base-{base}.")

        wfile = entry.get("weights_file")
        if not wfile or not wfile.endswith(".json"):
            raise ValueError(f"Portable radix consolidation requires JSON shard weights: {wfile}")
        path = self.growth_dir / wfile
        payload = json.loads(path.read_text(encoding="utf-8"))

        max_q = (base ** digits - 1) // 2
        sq_err = 0.0
        sq_ref = 0.0

        def _quant_matrix(mat: List[List[float]]) -> List[List[float]]:
            nonlocal sq_err, sq_ref
            out_m: List[List[float]] = []
            for row in mat:
                amax = max((abs(v) for v in row), default=0.0)
                scale = (amax / max_q) if amax > 0.0 else 0.0
                inv_s = (1.0 / scale) if scale > 0.0 else 0.0
                q_row: List[float] = []
                for v in row:
                    q = int(round(v * inv_s)) if scale > 0.0 else 0
                    if q > max_q:
                        q = max_q
                    elif q < -max_q:
                        q = -max_q
                    vh = q * scale
                    sq_err += (v - vh) ** 2
                    sq_ref += v * v
                    q_row.append(round(vh, 7))
                out_m.append(q_row)
            return out_m

        for t in payload.get("tensors", {}).values():
            if t["kind"] == "lora_shard":
                t["A"] = _quant_matrix(t["A"])
                t["B"] = _quant_matrix(t["B"])
            elif t["kind"] == "neuron_expansion":
                t["W_in"] = _quant_matrix(t["W_in"])
                t["W_out"] = _quant_matrix(t["W_out"])

        payload["packed_base5"] = (base == 5)
        payload["packed_radix"] = {"base": base, "digits": digits, "max_q": max_q}
        _write_json_atomic(path, payload)
        new_sha = _sha256_file(path)
        entry["packed_base5"] = (base == 5)
        entry["packed_radix"] = {"base": base, "digits": digits}
        entry["storage_bytes"] = path.stat().st_size
        entry["frozen_sha256"] = new_sha
        entry["updated_utc"] = _utc_now()
        self._save_manifest()

        rel_l2 = math.sqrt(sq_err / sq_ref) if sq_ref > 0.0 else 0.0
        return {
            "status": "RADIX_CONSOLIDATED",
            "shard_id": shard_id,
            "base": base,
            "digits": digits,
            "rel_l2": rel_l2,
            "frozen_sha256": new_sha,
        }


def verify_seed_integrity(
    weights_path: str | Path,
    expected_sha256: Optional[str],
    expected_base: Optional[int] = None,
) -> dict:
    """Cryptographically verify the immutable Base-3 or Base-5 seed archive against its birth receipt."""
    wp = Path(weights_path)
    if not wp.is_file():
        return {"status": "MISSING_SEED", "path": str(wp)}
    actual_sha = _sha256_file(wp)
    sha_ok = (expected_sha256 is None) or (actual_sha == expected_sha256.upper())
    return {
        "status": "SEED_INTACT" if sha_ok else "SEED_HASH_MISMATCH",
        "path": str(wp),
        "base": expected_base,
        "size_bytes": wp.stat().st_size,
        "actual_sha256": actual_sha,
        "expected_sha256": expected_sha256.upper() if expected_sha256 else None,
        "sha_match": sha_ok,
    }


# ===========================================================================
# 2. ContinualMemoryBridge — Persistent Episodic Memory + Lucy-R22 Hook
# ===========================================================================

class ContinualMemoryBridge:
    """Preserves Lucy's continuous learning across sessions.

    Features:
      - Atomic JSON persistence (<memory_dir>/continual_memory.json) with .bak snapshot.
      - Transactional neighbor-regression guard with `skip_idx` (exact Lucy-R22 v2.3.2
        invariant: updating fact k verifies all other facts j != k stay retrievable, and
        rolls back atomically on regression without false-rolling back on k itself).
      - Optional live bridge to lucy_r22/fly_clove_colony.py + jepa_loop.py (--lucy-dir),
        strictly read-only toward firmware22.py.
      - Exports (prompt, target) pairs for /consolidate into ParameterGrowthBank shards!
    """

    def __init__(
        self,
        memory_dir: str | Path,
        lucy_dir: Optional[str | Path] = None,
        colony_path: Optional[str | Path] = None,
    ) -> None:
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.store_path = self.memory_dir / "continual_memory.json"
        self.backup_path = self.memory_dir / "continual_memory.json.bak"
        self.state: dict = self._load_or_init()
        self.lucy_colony: Any = None
        self.lucy_status: str = "standalone_portable"
        if lucy_dir:
            self.attach_lucy_r22(lucy_dir, colony_path=colony_path)

    def _load_or_init(self) -> dict:
        if self.store_path.is_file():
            try:
                data = json.loads(self.store_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("facts"), list):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
            # Automatic crash recovery from .bak snapshot if primary store was corrupted
            if self.backup_path.is_file():
                try:
                    bak = json.loads(self.backup_path.read_text(encoding="utf-8"))
                    if isinstance(bak, dict) and isinstance(bak.get("facts"), list):
                        _write_json_atomic(self.store_path, bak)
                        return bak
                except (OSError, json.JSONDecodeError):
                    pass
        state = {
            "schema_version": MEMORY_SCHEMA_VERSION,
            "created_utc": _utc_now(),
            "updated_utc": _utc_now(),
            "commit_count": 0,
            "rollback_count": 0,
            "facts": [],
        }
        _write_json_atomic(self.store_path, state)
        return state

    def _save_state(self) -> None:
        if self.store_path.is_file():
            try:
                shutil.copy2(self.store_path, self.backup_path)
            except OSError:
                pass
        self.state["updated_utc"] = _utc_now()
        _write_json_atomic(self.store_path, self.state)

    def attach_lucy_r22(
        self,
        lucy_dir: str | Path,
        colony_path: Optional[str | Path] = None,
    ) -> Tuple[bool, str]:
        """Optionally attach Lucy-R22's real ColonyMemory without touching firmware22.py."""
        ldir = Path(lucy_dir).resolve()
        if not ldir.is_dir():
            self.lucy_status = f"lucy_dir_missing:{ldir}"
            return False, self.lucy_status
        if str(ldir) not in sys.path:
            sys.path.insert(0, str(ldir))
        try:
            import fly_clove_colony  # type: ignore
            if hasattr(fly_clove_colony, "ColonyMemory"):
                cpath = Path(colony_path) if colony_path else (self.memory_dir / "lucy_colony.json")
                if cpath.is_file() and hasattr(fly_clove_colony.ColonyMemory, "load"):
                    self.lucy_colony = fly_clove_colony.ColonyMemory.load(str(cpath))
                else:
                    self.lucy_colony = fly_clove_colony.ColonyMemory()
                self.lucy_status = f"lucy_r22_attached:{ldir.name}"
                return True, self.lucy_status
            self.lucy_status = "lucy_r22_module_loaded_no_ColonyMemory"
            return False, self.lucy_status
        except Exception as exc:
            self.lucy_status = f"lucy_r22_attach_fallback:{type(exc).__name__}"
            return False, f"{self.lucy_status} ({exc})"

    @staticmethod
    def _score_fact(query_tokens: Sequence[str], fact: dict) -> float:
        if not query_tokens:
            return 0.0
        q_set = set(query_tokens)
        key_toks = set(_tokenize_simple(fact.get("key", "")))
        val_toks = set(_tokenize_simple(fact.get("value", "")))
        key_overlap = len(q_set & key_toks)
        val_overlap = len(q_set & val_toks)
        denom = max(1, len(q_set))
        return (2.5 * key_overlap + 1.0 * val_overlap) / denom

    def _verify_sibling_retention(
        self,
        facts: List[dict],
        skip_idx: Optional[int] = None,
        extra_verifier: Optional[Callable[[List[dict], Optional[int]], bool]] = None,
    ) -> Tuple[bool, Optional[str]]:
        """Transactional neighbor-regression check with `skip_idx` (Lucy-R22 v2.3.2 invariant).

        Checks that every sibling fact `i != skip_idx` remains top-ranked when queried by its
        own key (and runs optional custom verifier). Skipping `skip_idx` prevents false
        self-rollbacks during legitimate UPDATE commits!
        """
        if extra_verifier is not None:
            if not extra_verifier(facts, skip_idx):
                return False, "custom_verifier_rejected"

        for idx, fact in enumerate(facts):
            if skip_idx is not None and idx == skip_idx:
                continue
            q_toks = _tokenize_simple(fact["key"])
            if not q_toks:
                continue
            scored = sorted(
                ((self._score_fact(q_toks, f), i) for i, f in enumerate(facts)),
                key=lambda pair: (-pair[0], pair[1]),
            )
            top_indices = [i for sc, i in scored[:3] if sc > 0.0]
            if idx not in top_indices:
                return False, f"sibling_regression_at_idx={idx}_key={fact['key']!r}"
        return True, None

    def teach(
        self,
        key: str,
        value: str,
        source: str = "user",
        extra_verifier: Optional[Callable[[List[dict], Optional[int]], bool]] = None,
    ) -> dict:
        """Add a new fact or perform a guarded UPDATE if `key` already exists."""
        clean_key = key.strip()
        clean_val = value.strip()
        if not clean_key or not clean_val:
            raise ValueError("Both key and value must be non-empty.")

        facts: List[dict] = self.state.setdefault("facts", [])
        snapshot = json.loads(json.dumps(facts))

        existing_idx: Optional[int] = None
        for i, f in enumerate(facts):
            if f["key"].strip().lower() == clean_key.lower():
                existing_idx = i
                break

        if existing_idx is not None:
            action = "UPDATE"
            old_val = facts[existing_idx]["value"]
            facts[existing_idx] = {
                **facts[existing_idx],
                "key": clean_key,
                "value": clean_val,
                "source": source,
                "revision": int(facts[existing_idx].get("revision", 1)) + 1,
                "updated_utc": _utc_now(),
            }
            skip_idx = existing_idx
        else:
            action = "INSERT"
            old_val = None
            facts.append({
                "key": clean_key,
                "value": clean_val,
                "source": source,
                "revision": 1,
                "created_utc": _utc_now(),
                "updated_utc": _utc_now(),
            })
            skip_idx = len(facts) - 1

        ok, reason = self._verify_sibling_retention(facts, skip_idx=skip_idx, extra_verifier=extra_verifier)
        if not ok:
            self.state["facts"] = snapshot
            self.state["rollback_count"] = int(self.state.get("rollback_count", 0)) + 1
            self._save_state()
            return {
                "status": "ROLLED_BACK",
                "action": action,
                "key": clean_key,
                "reason": reason,
                "fact_count": len(self.state["facts"]),
            }

        self.state["commit_count"] = int(self.state.get("commit_count", 0)) + 1
        self._save_state()
        return {
            "status": "COMMITTED",
            "action": action,
            "key": clean_key,
            "old_value": old_val,
            "value": clean_val,
            "skip_idx": skip_idx,
            "fact_count": len(self.state["facts"]),
        }

    def recall(self, query: str, top_k: int = 5) -> List[dict]:
        q_toks = _tokenize_simple(query)
        facts = self.state.get("facts", [])
        if not q_toks or not facts:
            return []
        scored = []
        for f in facts:
            sc = self._score_fact(q_toks, f)
            if sc > 0.0:
                scored.append((sc, f))
        scored.sort(key=lambda pair: -pair[0])
        return [{**f, "score": round(sc, 4)} for sc, f in scored[:top_k]]

    def forget(self, key: str) -> bool:
        clean_key = key.strip().lower()
        facts = self.state.get("facts", [])
        before = len(facts)
        self.state["facts"] = [f for f in facts if f["key"].strip().lower() != clean_key]
        if len(self.state["facts"]) != before:
            self._save_state()
            return True
        return False

    def list_facts(self) -> List[dict]:
        return list(self.state.get("facts", []))

    def build_context_block(self, prompt: str, top_k: int = 5) -> str:
        """Build a compact verified-memory prefix for live chat context injection."""
        hits = self.recall(prompt, top_k=top_k)
        if not hits:
            # Always include up to 3 most recently learned facts if store is small
            recent = self.state.get("facts", [])[-3:]
            if not recent:
                return ""
            hits = recent
        lines = ["[Verified Continual Memory]"]
        for h in hits:
            lines.append(f"- {h['key']}: {h['value']}")
        return "\n".join(lines)

    def export_consolidation_pairs(self) -> List[Tuple[str, str]]:
        """Export taught facts as (prompt, target) training pairs for /consolidate into grown parameters."""
        pairs: List[Tuple[str, str]] = []
        for f in self.state.get("facts", []):
            pairs.append((f"What is {f['key']}?", f"{f['key']} is {f['value']}."))
        return pairs

    # -----------------------------------------------------------------------
    # Persistent Cross-Restart Session Continuity (Anti-Amnesia)
    # -----------------------------------------------------------------------

    @property
    def session_path(self) -> Path:
        return self.memory_dir / "session_history.json"

    def _load_session_doc(self) -> dict:
        if self.session_path.is_file():
            try:
                return json.loads(self.session_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        return {"schema_version": MEMORY_SCHEMA_VERSION, "updated_utc": _utc_now(), "turns": []}

    def append_turn(self, user_text: str, assistant_text: str, max_stored_turns: int = 64) -> int:
        """Persist a (user, assistant) chat turn atomically so the model never wakes up blank."""
        doc = self._load_session_doc()
        turns: List[dict] = doc.setdefault("turns", [])
        turns.append({
            "utc": _utc_now(),
            "user": user_text,
            "assistant": assistant_text,
        })
        if len(turns) > max_stored_turns:
            doc["turns"] = turns[-max_stored_turns:]
        doc["updated_utc"] = _utc_now()
        _write_json_atomic(self.session_path, doc)
        return len(doc["turns"])

    def get_recent_turns(self, max_turns: int = 8) -> List[Dict[str, str]]:
        """Restore the last `max_turns` chat exchanges formatted as role/content messages."""
        doc = self._load_session_doc()
        turns = doc.get("turns", [])[-max(0, int(max_turns)) :]
        msgs: List[Dict[str, str]] = []
        for t in turns:
            if t.get("user"):
                msgs.append({"role": "user", "content": str(t["user"])})
            if t.get("assistant"):
                msgs.append({"role": "assistant", "content": str(t["assistant"])})
        return msgs

    def clear_turns(self) -> None:
        """Clear saved conversation turns while keeping all taught continual facts untouched."""
        _write_json_atomic(
            self.session_path,
            {"schema_version": MEMORY_SCHEMA_VERSION, "updated_utc": _utc_now(), "turns": []},
        )

    def session_turn_count(self) -> int:
        return len(self._load_session_doc().get("turns", []))

    # -----------------------------------------------------------------------
    # Autonomous Conversational Fact Extraction & Sleep Consolidation Ledger
    # -----------------------------------------------------------------------

    def auto_extract_and_teach(self, user_text: str) -> List[dict]:
        """Extract conservative personal/project facts from natural chat & commit via skip_idx guard.

        Skips unchanged (key, value) pairs so repeated phrasing never bumps revision counts
        or triggers unnecessary sleep consolidation cycles.
        """
        candidates = extract_candidate_facts(user_text)
        if not candidates:
            return []
        existing = {
            f["key"].strip().lower(): f["value"].strip().lower()
            for f in self.state.get("facts", [])
        }
        committed: List[dict] = []
        for k, v in candidates:
            if existing.get(k.strip().lower()) == v.strip().lower():
                continue
            res = self.teach(k, v, source="auto_chat")
            if res.get("status") == "COMMITTED":
                existing[k.strip().lower()] = v.strip().lower()
                committed.append(res)
        return committed

    def unconsolidated_facts(self) -> List[dict]:
        """Return facts added or updated since their last weight-consolidation sleep cycle."""
        pending: List[dict] = []
        for f in self.state.get("facts", []):
            rev = int(f.get("revision", 1))
            cons_rev = int(f.get("consolidated_revision", 0))
            if cons_rev < rev:
                pending.append(dict(f))
        return pending

    def mark_fact_consolidated(self, key: str, shard_id: str) -> bool:
        """Stamp a fact's current revision as distilled into a grown parameter shard."""
        clean_key = key.strip().lower()
        for f in self.state.get("facts", []):
            if f["key"].strip().lower() == clean_key:
                f["consolidated_revision"] = int(f.get("revision", 1))
                f["consolidated_shard_id"] = shard_id
                f["consolidated_utc"] = _utc_now()
                self._save_state()
                return True
        return False

    @property
    def sleep_log_path(self) -> Path:
        return self.memory_dir / "sleep_log.json"

    def _load_sleep_doc(self) -> dict:
        if self.sleep_log_path.is_file():
            try:
                return json.loads(self.sleep_log_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        return {"schema_version": MEMORY_SCHEMA_VERSION, "updated_utc": _utc_now(), "cycles": []}

    def record_sleep_cycle(self, receipt: dict, max_cycles: int = 128) -> Path:
        """Atomically append a Sleep Consolidation receipt to memory/sleep_log.json."""
        doc = self._load_sleep_doc()
        cycles: List[dict] = doc.setdefault("cycles", [])
        entry = {"utc": _utc_now(), **receipt}
        cycles.append(entry)
        if len(cycles) > max_cycles:
            doc["cycles"] = cycles[-max_cycles:]
        doc["updated_utc"] = _utc_now()
        _write_json_atomic(self.sleep_log_path, doc)
        return self.sleep_log_path

    def list_sleep_cycles(self) -> List[dict]:
        return list(self._load_sleep_doc().get("cycles", []))


_QUESTION_LEAD_RE = re.compile(
    r"^\s*(?:what|who|where|when|why|how|do|does|did|can|could|is|are|was|were|will|would|should|have|has)\b",
    re.IGNORECASE,
)

_FACT_STOP_KEYS = {
    "it", "this", "that", "there", "here", "something", "anything", "nothing",
    "everything", "question", "problem", "issue", "answer", "thought", "idea",
}


def _clean_extracted_phrase(text: str, max_len: int = 96) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip(" \t\r\n.,;:!\"'()-")
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" ,;:-")
    return cleaned


def extract_candidate_facts(user_text: str) -> List[Tuple[str, str]]:
    """Conservatively extract high-confidence personal/project (key, value) facts from chat.

    Designed for zero false positives on questions or code snippets:
      - Ignores questions ending in '?' or starting with interrogative words.
      - Recognizes explicit cues ("remember that X is Y", "my name is X", "call me X",
        "my favorite X is Y", "my <subject> is <value>", "I live in <place>",
        "I am working on <project>").
    """
    raw = (user_text or "").strip()
    if not raw or len(raw) > 500 or raw.startswith("/"):
        return []

    results: List[Tuple[str, str]] = []
    seen_keys: set[str] = set()

    def _add(k: str, v: str) -> None:
        ck = _clean_extracted_phrase(k, max_len=48)
        cv = _clean_extracted_phrase(v, max_len=96)
        if not ck or not cv or len(ck) < 2 or len(cv) < 1:
            return
        low_k = ck.lower()
        if low_k in _FACT_STOP_KEYS or low_k in seen_keys:
            return
        if cv.lower() in ("what", "who", "where", "when", "why", "how", "?"):
            return
        seen_keys.add(low_k)
        results.append((ck, cv))

    # Split multi-sentence turns while ignoring question sentences
    clauses = re.split(r"(?<=[.!;\n])\s+", raw)
    for clause in clauses:
        s = clause.strip()
        if not s or "?" in s or _QUESTION_LEAD_RE.match(s):
            continue

        # 1. Explicit "remember (that) <key> is/are/= <val>"
        m = re.match(
            r"^(?:please\s+)?(?:remember|don'?t\s+forget|note)\s+(?:that\s+)?([A-Za-z][A-Za-z0-9 _'-]{1,42}?)\s+(?:is|are|=)\s+(.+)$",
            s,
            re.IGNORECASE,
        )
        if m:
            k_part, v_part = m.group(1).strip(), m.group(2).strip()
            k_part = re.sub(r"^my\s+", "", k_part, flags=re.IGNORECASE)
            _add(k_part, v_part)
            continue

        # 2. "my name is <name>" / "call me <name>"
        m = re.match(r"^(?:hi[,!\s]+|hello[,!\s]+|hey[,!\s]+)?(?:my\s+name\s+is|call\s+me)\s+([A-Za-z][A-Za-z0-9 .'-]{1,40})$", s, re.IGNORECASE)
        if m:
            _add("user name", m.group(1))
            continue

        # 3. "my favorite <thing> is <val>"
        m = re.match(
            r"^my\s+favou?rite\s+([A-Za-z][A-Za-z0-9 _'-]{1,32}?)\s+is\s+(.+)$",
            s,
            re.IGNORECASE,
        )
        if m:
            _add(f"favorite {m.group(1).strip()}", m.group(2))
            continue

        # 4. "my <1-4 word subject> is <val>"
        m = re.match(
            r"^my\s+([A-Za-z][A-Za-z0-9 _'-]{1,34}?)\s+is\s+(.+)$",
            s,
            re.IGNORECASE,
        )
        if m and len(m.group(1).split()) <= 4:
            _add(m.group(1), m.group(2))
            continue

        # 5. "I live in <place>"
        m = re.match(r"^i\s+live\s+in\s+([A-Za-z0-9 ,.'-]{2,64})$", s, re.IGNORECASE)
        if m:
            _add("location", m.group(1))
            continue

        # 6. "I am / I'm working on <project>"
        m = re.match(r"^i(?:'m|\s+am)\s+working\s+on\s+(.{2,80})$", s, re.IGNORECASE)
        if m:
            _add("current project", m.group(1))
            continue

    return results

