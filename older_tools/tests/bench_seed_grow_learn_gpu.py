#!/usr/bin/env python3
"""
bench_seed_grow_learn_gpu.py — End-to-End RTX 4090 Proof Harness:
  Base-5 & Base-3 Seed -> Verify -> Grow Parameters -> Lucy Local Learning ->
  Freeze -> Native Base-5/3 Shard Packing -> Full Restart -> Retention & Seed Integrity Check.

License: PolyForm Noncommercial License 1.0.0

Usage (Windows RTX 4090 or Linux GPU):
  python tests/bench_seed_grow_learn_gpu.py --model "D:\\models\\Qwen2.5-3B-Instruct" --out "D:\\work\\seed_proof" --bases 5 3
  python tests/bench_seed_grow_learn_gpu.py --help
"""
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from engine.continual_memory import ContinualMemoryBridge, verify_seed_integrity  # noqa: E402
from engine.model_packager import package_converted_model  # noqa: E402
from engine.runtime_loader import StudioLiveModel  # noqa: E402


def _vram_mb() -> float:
    import torch

    if torch.cuda.is_available():
        return round(torch.cuda.memory_allocated(0) / 1e6, 2)
    return 0.0


def run_one_base(
    model_path: Path,
    out_root: Path,
    base: int,
    device: str,
    rank: int,
    layers: str,
    steps: int,
    lr: float,
    max_new_tokens: int,
) -> dict:
    import torch

    # Sweet-spot precision stops: Base-5 D=2 (stop 1) and Base-3 D=3 (stop 2)
    precision_idx = 1 if base == 5 else 2
    digits_pack = 2 if base == 5 else 3
    pkg_dir = out_root / f"seed_b{base}_pkg"

    print(f"\n{'=' * 74}")
    print(f"[BASE-{base} SEED PROOF] Packaging {model_path.name} -> {pkg_dir}")
    print(f"{'=' * 74}")

    t_pkg0 = time.perf_counter()
    pkg_receipt = package_converted_model(
        source_path=model_path,
        package_dir=pkg_dir,
        base=base,
        precision_idx=precision_idx,
        device_target=device,
        context_len=4096,
        ram_budget_mb=1024,
    )
    t_pkg = round(time.perf_counter() - t_pkg0, 2)

    # 1. Pre-growth seed integrity verification
    proc_pre = subprocess.run(
        [sys.executable, "-B", str(pkg_dir / "launch_model.py"), "--verify-seed"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_pre.returncode != 0 or "SEED_VERIFY_PASS" not in proc_pre.stdout:
        raise RuntimeError(f"Pre-growth --verify-seed failed:\n{proc_pre.stdout}\n{proc_pre.stderr}")

    # 2. Load live model directly from Base-5 / Base-3 .lqp seed
    live = StudioLiveModel(pkg_dir, device_target=device, context_len=4096)
    vram_base = _vram_mb()
    memory = ContinualMemoryBridge(pkg_dir / "memory")

    novel_key = "workshop_beacon"
    novel_val = "Obsidian-Quinary-4090"
    novel_q = "What is the name of Jonathan's workshop beacon?"
    control_q = "What is 12 plus 15? Answer briefly."

    base_novel_reply, base_stats = live.generate_reply(
        [{"role": "user", "content": novel_q}], max_new_tokens=max_new_tokens
    )
    base_ctrl_reply, _ = live.generate_reply(
        [{"role": "user", "content": control_q}], max_new_tokens=max_new_tokens
    )
    print(f"[BASELINE Base-{base}] tok/s={base_stats['decode_tok_s']} VRAM={vram_base} MB")
    print(f"  Novel Q   -> {base_novel_reply[:120]!r}")
    print(f"  Control Q -> {base_ctrl_reply[:120]!r}")

    # 3. Grow brand-new parameters on top of the frozen Base-5/Base-3 seed
    grow_res = live.grow_parameters(
        kind="lora_shard",
        rank=rank,
        layers=layers,
        name=f"lucy_local_b{base}",
    )
    vram_grown = _vram_mb()
    print(
        f"[GROW Base-{base}] shard={grow_res['shard_id']} +{grow_res['added_params']:,} params "
        f"({grow_res['layers_grown']} layers) VRAM={vram_grown} MB"
    )

    # 4. Lucy-style backprop-free local learning + continual memory commit + session continuity
    local_res = live.learn_local(novel_q, f"Jonathan's workshop beacon is {novel_val}.", steps=steps, lr=lr)
    mem_res = memory.teach(novel_key, f"Jonathan's workshop beacon is {novel_val}")
    memory.append_turn(novel_q, f"Jonathan's workshop beacon is {novel_val}.")
    print(f"[LOCAL LEARN Base-{base}] {local_res}")

    # 5. Freeze learned shard + pack it natively into Base-5 or Base-3!
    frozen_ids = live.freeze_active_shards()
    packed_res = live.pack_frozen_shards_to_radix(base=base, digits=digits_pack)
    vram_packed = _vram_mb()
    print(f"[FREEZE & PACK Base-{base}] frozen={frozen_ids} packed={packed_res} VRAM={vram_packed} MB")

    # 6. Full Restart Simulation (drop all objects & reload fresh from disk)
    del live, memory
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    live2 = StudioLiveModel(pkg_dir, device_target=device, context_len=4096)
    mem2 = ContinualMemoryBridge(pkg_dir / "memory")
    restored_turns = mem2.get_recent_turns(max_turns=4)
    ctx_block = mem2.build_context_block(novel_q)

    post_msgs = []
    if ctx_block:
        post_msgs.append({"role": "system", "content": ctx_block})
    post_msgs.extend(restored_turns)
    post_msgs.append({"role": "user", "content": novel_q})

    post_novel_reply, post_stats = live2.generate_reply(post_msgs, max_new_tokens=max_new_tokens)
    post_ctrl_reply, _ = live2.generate_reply(
        [{"role": "user", "content": control_q}], max_new_tokens=max_new_tokens
    )
    retained = novel_val.lower() in post_novel_reply.lower()
    control_ok = "27" in post_ctrl_reply
    print(f"[POST-RESTART Base-{base}] retained={retained} control_ok={control_ok} tok/s={post_stats['decode_tok_s']}")
    print(f"  Novel Q   -> {post_novel_reply[:140]!r}")
    print(f"  Control Q -> {post_ctrl_reply[:140]!r}")

    # 7. Post-growth cryptographic seed integrity check
    rt_cfg = json.loads((pkg_dir / "runtime_config.json").read_text(encoding="utf-8"))
    weights_path = pkg_dir / rt_cfg["weights_file"]
    seed_check = verify_seed_integrity(weights_path, expected_sha256=pkg_receipt["output_sha256"], expected_base=base)
    proc_post = subprocess.run(
        [sys.executable, "-B", str(pkg_dir / "launch_model.py"), "--verify-seed"],
        capture_output=True,
        text=True,
        check=False,
    )
    seed_pass = (proc_post.returncode == 0 and "SEED_VERIFY_PASS" in proc_post.stdout and seed_check["sha_match"])

    del live2, mem2
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "base": base,
        "precision_idx": precision_idx,
        "package_dir": str(pkg_dir),
        "package_sec": t_pkg,
        "seed_sha256_birth": pkg_receipt["output_sha256"],
        "seed_sha256_post": seed_check.get("actual_sha256"),
        "seed_untouched": seed_pass,
        "orig_bytes": pkg_receipt["orig_bytes"],
        "seed_bytes": pkg_receipt["output_bytes"],
        "peak_conv_rss_mb": pkg_receipt["peak_rss_mb"],
        "vram_base_mb": vram_base,
        "vram_after_grow_mb": vram_grown,
        "vram_after_radix_pack_mb": vram_packed,
        "added_params": grow_res["added_params"],
        "local_learn": local_res,
        "memory_commit": mem_res,
        "radix_packed_shards": packed_res,
        "baseline_tok_s": base_stats["decode_tok_s"],
        "post_restart_tok_s": post_stats["decode_tok_s"],
        "baseline_novel_reply": base_novel_reply,
        "post_restart_novel_reply": post_novel_reply,
        "post_restart_retained": retained,
        "baseline_control_reply": base_ctrl_reply,
        "post_restart_control_reply": post_ctrl_reply,
        "control_non_forgetting_ok": control_ok,
    }


def _parse_bases_arg(raw_items: list[str]) -> list[int]:
    bases: list[int] = []
    for item in raw_items:
        for part in str(item).split(","):
            part = part.strip()
            if not part:
                continue
            val = int(part)
            if val not in (3, 5):
                raise ValueError(f"Invalid radix base {val!r}; expected 3 or 5.")
            if val not in bases:
                bases.append(val)
    return bases or [5, 3]


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end Base-5/Base-3 Seed + Grow + Lucy Local-Learn GPU Proof")
    ap.add_argument("--model", required=True, help="Read-only HuggingFace model directory (.safetensors + config + tokenizer)")
    ap.add_argument(
        "--out",
        default=str(STUDIO_ROOT / "seed_proof_out"),
        help="Separate output directory for packaged seeds and JSON receipt (default: <studio>/seed_proof_out)",
    )
    ap.add_argument(
        "--bases",
        nargs="+",
        default=["5", "3"],
        help="Radix bases to prove: accepts '5 3' or '5,3' (default: 5 3)",
    )
    ap.add_argument("--device", choices=["ram", "vram", "hybrid"], default="hybrid")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--layers", type=str, default="top4")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument(
        "--_single-base",
        type=int,
        choices=[3, 5],
        default=None,
        help=argparse.SUPPRESS,
    )
    args = ap.parse_args()

    model_path = Path(args.model).resolve()
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # Child mode: run exactly ONE base in a fresh OS process (clean <= 1024 MB RSS baseline!)
    if args._single_base is not None:
        base = int(args._single_base)
        res = run_one_base(
            model_path=model_path,
            out_root=out_root,
            base=base,
            device=args.device,
            rank=args.rank,
            layers=args.layers,
            steps=args.steps,
            lr=args.lr,
            max_new_tokens=args.max_new_tokens,
        )
        per_base_json = out_root / f"seed_b{base}_result.json"
        per_base_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0

    bases = _parse_bases_arg(args.bases)
    results = []
    if len(bases) == 1:
        results.append(
            run_one_base(
                model_path=model_path,
                out_root=out_root,
                base=bases[0],
                device=args.device,
                rank=args.rank,
                layers=args.layers,
                steps=args.steps,
                lr=args.lr,
                max_new_tokens=args.max_new_tokens,
            )
        )
    else:
        # Spawn one fresh subprocess per base so PyTorch/CPython allocator pools from Base-5
        # never inflate OS RSS during Base-3's strict <= 1024 MB streaming conversion!
        script_path = Path(__file__).resolve()
        for base in bases:
            per_base_json = out_root / f"seed_b{base}_result.json"
            if per_base_json.exists():
                per_base_json.unlink()
            cmd = [
                sys.executable,
                "-B",
                str(script_path),
                "--model",
                str(model_path),
                "--out",
                str(out_root),
                "--device",
                args.device,
                "--rank",
                str(args.rank),
                "--layers",
                args.layers,
                "--steps",
                str(args.steps),
                "--lr",
                str(args.lr),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--_single-base",
                str(base),
            ]
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0 or not per_base_json.is_file():
                raise RuntimeError(
                    f"Isolated child process failed for Base-{base} (exit={proc.returncode})."
                )
            results.append(json.loads(per_base_json.read_text(encoding="utf-8")))

    receipt = {
        "schema_version": "2.3.9",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_model": str(model_path),
        "device": args.device,
        "results": results,
        "all_seeds_untouched": all(r["seed_untouched"] for r in results),
        "all_retained_post_restart": all(r["post_restart_retained"] for r in results),
        "all_control_ok": all(r["control_non_forgetting_ok"] for r in results),
    }
    out_json = out_root / "seed_grow_learn_receipt.json"
    out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved RTX 4090 Seed-Grow-Learn receipt -> {out_json}")
    print(
        f"Summary: seeds_untouched={receipt['all_seeds_untouched']} | "
        f"retained_post_restart={receipt['all_retained_post_restart']} | "
        f"control_ok={receipt['all_control_ok']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
