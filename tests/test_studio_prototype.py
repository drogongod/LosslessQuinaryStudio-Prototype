#!/usr/bin/env python3
"""
test_studio_prototype.py — End-to-end bug-shaker test suite for LosslessQuinaryStudio Prototype.

Runs completely standalone with Python stdlib (no torch/numpy required) and gcc:
1. Synthesizes a multi-dtype .safetensors model folder (BF16, FP16, F32) containing hard edge cases:
   - +0.0 and -0.0
   - BF16 & FP16 subnormals (smallest positive/negative denorms)
   - NaN and +/-Inf payload bits
   - Huge outliers mixed with tiny weights inside the same group
   - Accompanying config.json, tokenizer.json, and upstream LICENSE
2. Tests Lossless Exact (stop 4) in BOTH Base-3 (Ternary) and Base-5 (Quinary):
   - Verifies raw_bits_mismatch == 0 on disk read-back for every single weight!
   - Verifies Peak RSS strictly < 1024 MB.
3. Tests Packed Fast stops (D=3, D=2, D=1) in BOTH Base-3 and Base-5:
   - Verifies monotonic relative L2 error (D=3 <= D=2 <= D=1) and valid LQPP1 output.
4. Tests full self-contained model packaging (RAM / VRAM / Hybrid):
   - Verifies copied model_files/, native/src/ C & CUDA sources, LICENSE, THIRD_PARTY_NOTICES.txt,
     runtime_config.json, launch_model.py, Run_Model.bat, weights/conversion_receipt.json.
   - Compiles studio_runtime_cpu.c with -O3 -Wall -Wextra -Werror (0 warnings) and executes
     generated launch_model.py --self-test (ctypes C oracle diff < 1e-4!).
5. Tests safety guards:
   - Read-only source guard refuses writing package inside source folder.
   - Cooperative Cancel cleanly aborts mid-stream and leaves 0 partial temp files behind.
"""
from __future__ import annotations

import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from engine.low_ram_codec import (  # noqa: E402
    ConversionCancelled,
    convert_model_streaming,
    quick_scan_safetensors,
)
from engine.model_packager import package_converted_model  # noqa: E402


def _f32_to_bf16_u16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    # Round-to-nearest-even to BF16
    rounding = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding) >> 16) & 0xFFFF


def _f32_to_fp16_u16(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def _make_synthetic_safetensors_dir(root: Path) -> Path:
    model_dir = root / "synthetic_qwen_mini"
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. BF16 linear tensor (64 x 256) with -0.0, subnormals, outliers & realistic LLM weights
    rows_bf16, cols_bf16 = 64, 256
    bf16_bits = []
    edge_bf16 = [
        0x0000,  # +0.0
        0x8000,  # -0.0
        0x0001,  # smallest positive BF16 subnormal
        0x8001,  # smallest negative BF16 subnormal
        0x007F,  # largest positive BF16 subnormal
    ]
    for idx in range(rows_bf16 * cols_bf16):
        if idx < len(edge_bf16):
            bf16_bits.append(edge_bf16[idx])
        else:
            val = math.sin(idx * 0.137) * (1.8 if (idx % 53 == 0) else 0.18)
            bf16_bits.append(_f32_to_bf16_u16(val))
    bf16_raw = struct.pack(f"<{len(bf16_bits)}H", *bf16_bits)

    # 2. FP16 linear tensor (64 x 128) with -0.0, subnormals, outliers & dense weights
    rows_fp16, cols_fp16 = 64, 128
    fp16_bits = []
    edge_fp16 = [
        0x0000,  # +0.0
        0x8000,  # -0.0
        0x0001,  # smallest positive FP16 subnormal
        0x8001,  # smallest negative FP16 subnormal
        0x03FF,  # largest FP16 subnormal
    ]
    for idx in range(rows_fp16 * cols_fp16):
        if idx < len(edge_fp16):
            fp16_bits.append(edge_fp16[idx])
        else:
            val = math.cos(idx * 0.211) * (1.5 if (idx % 37 == 0) else 0.25)
            fp16_bits.append(_f32_to_fp16_u16(val))
    fp16_raw = struct.pack(f"<{len(fp16_bits)}H", *fp16_bits)

    # 3. Dedicated BF16 IEEE-754 extreme edge-case vector (NaN payloads, +/-Inf, +/-max finite, subnormals)
    extreme_bf16 = [0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x7F80, 0xFF80, 0x7FC1, 0x7F7F, 0xFF7F]
    extreme_bf16_raw = struct.pack(f"<{len(extreme_bf16)}H", *extreme_bf16)

    # 4. F32 norm vector (128,) — kept raw in packed mode, bit-exact in lossless mode
    f32_vals = [1.0 + 0.01 * math.sin(i) for i in range(128)]
    f32_vals[0] = -0.0
    f32_vals[1] = 1e-40  # subnormal F32
    f32_raw = struct.pack(f"<{len(f32_vals)}f", *f32_vals)

    # Assemble safetensors header
    offset = 0
    header = {
        "__metadata__": {"format": "pt", "source": "synthetic_bug_shaker"},
        "model.layers.0.self_attn.q_proj.weight": {
            "dtype": "BF16",
            "shape": [rows_bf16, cols_bf16],
            "data_offsets": [offset, offset + len(bf16_raw)],
        },
    }
    offset += len(bf16_raw)
    header["model.layers.0.mlp.down_proj.weight"] = {
        "dtype": "F16",
        "shape": [rows_fp16, cols_fp16],
        "data_offsets": [offset, offset + len(fp16_raw)],
    }
    offset += len(fp16_raw)
    header["model.layers.0.ieee_extreme_edge.weight"] = {
        "dtype": "BF16",
        "shape": [len(extreme_bf16)],
        "data_offsets": [offset, offset + len(extreme_bf16_raw)],
    }
    offset += len(extreme_bf16_raw)
    header["model.layers.0.input_layernorm.weight"] = {
        "dtype": "F32",
        "shape": [128],
        "data_offsets": [offset, offset + len(f32_raw)],
    }
    offset += len(f32_raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    st_path = model_dir / "model.safetensors"
    with open(st_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(bf16_raw)
        f.write(fp16_raw)
        f.write(extreme_bf16_raw)
        f.write(f32_raw)

    # Support files (must be copied read-only into packaged model)
    (model_dir / "config.json").write_text(
        json.dumps({"architectures": ["Qwen2ForCausalLM"], "hidden_size": 256}, indent=2),
        encoding="utf-8",
    )
    (model_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"vocab": {"<eos>": 0}}}, indent=2),
        encoding="utf-8",
    )
    (model_dir / "LICENSE").write_text("Apache-2.0 Upstream Model License Placeholder\n", encoding="utf-8")
    return model_dir


def run_all_tests() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="lqs_studio_proto_test_"))
    try:
        model_dir = _make_synthetic_safetensors_dir(tmp)

        # 1. Quick scan (zero torch)
        scan = quick_scan_safetensors(model_dir)
        assert len(scan["files"]) == 1, scan
        assert scan["tensor_count"] == 4, scan
        assert scan["total_params"] == (64 * 256 + 64 * 128 + 10 + 128), scan
        assert scan["linear_share"] > 0.9, scan
        print(f"[PASS 1/10] Quick scan OK: {scan['tensor_count']} tensors, {scan['total_params']} params, linear_share={scan['linear_share']:.3f}")

        # 2. Lossless Exact (stop=4) in Base-3 & Base-5 -> raw_bits_mismatch == 0
        for base in (3, 5):
            out_lqs = tmp / f"lossless_b{base}.lqs"
            rec = convert_model_streaming(model_dir, out_lqs, base=base, precision_idx=4, ram_budget_mb=512)
            assert rec["status"] == "PASS" and rec["is_lossless"] is True, rec
            assert rec["raw_bits_mismatch"] == 0, rec
            assert rec["peak_rss_under_cap"] is True and rec["peak_rss_mb"] < 512.0, rec
            assert out_lqs.is_file() and out_lqs.stat().st_size > 0
            print(
                f"[PASS 2/10] Lossless Base-{base}: raw_bits_mismatch=0 | "
                f"ratio={rec['ratio_vs_orig']:.4f}x | neg_zeros={rec['neg_zero_count']} | peak_rss={rec['peak_rss_mb']} MB"
            )

        # 3. Packed stops (D=3, D=2, D=1) in Base-3 & Base-5 -> strictly monotonic L2 error
        for base in (3, 5):
            l2_by_stop = {}
            for stop_idx in (2, 1, 0):  # D=3, D=2, D=1
                out_lqp = tmp / f"packed_b{base}_s{stop_idx}.lqp"
                rec = convert_model_streaming(model_dir, out_lqp, base=base, precision_idx=stop_idx, ram_budget_mb=512)
                assert rec["format"] == "LQPP1_PACKED", rec
                assert rec["peak_rss_under_cap"] is True and rec["peak_rss_mb"] < 512.0, rec
                assert rec["measured_rel_l2"] > 1e-4, f"Expected real packed quantization error on 64x256/64x128 linears: {rec}"
                l2_by_stop[stop_idx] = rec["measured_rel_l2"]
            assert l2_by_stop[2] < l2_by_stop[1], f"Base-{base} D=3 vs D=2 error not strictly monotonic: {l2_by_stop}"
            assert l2_by_stop[1] < l2_by_stop[0], f"Base-{base} D=2 vs D=1 error not strictly monotonic: {l2_by_stop}"
            print(
                f"[PASS 3/10] Packed Base-{base} strictly monotonic L2 error: "
                f"D=3={l2_by_stop[2]:.6f} < D=2={l2_by_stop[1]:.6f} < D=1={l2_by_stop[0]:.6f}"
            )

        # 4. Full self-contained model package (Base-5 D=2, Hybrid) + native C compile + launcher self-test
        pkg_dir = tmp / "packaged_qwen_b5_d2"
        pkg_rec = package_converted_model(
            source_path=model_dir,
            package_dir=pkg_dir,
            base=5,
            precision_idx=1,
            device_target="hybrid",
            context_len=8192,
            ram_budget_mb=512,
        )
        expected_paths = [
            pkg_dir / "runtime_config.json",
            pkg_dir / "launch_model.py",
            pkg_dir / "Run_Model.bat",
            pkg_dir / "LICENSE",
            pkg_dir / "THIRD_PARTY_NOTICES.txt",
            pkg_dir / "weights" / "conversion_receipt.json",
            pkg_dir / "model_files" / "config.json",
            pkg_dir / "model_files" / "tokenizer.json",
            pkg_dir / "model_files" / "UPSTREAM_LICENSE",
            pkg_dir / "runtime" / "low_ram_codec.py",
            pkg_dir / "runtime" / "continual_memory.py",
            pkg_dir / "runtime" / "runtime_loader.py",
            pkg_dir / "native" / "src" / "studio_runtime_cpu.c",
            pkg_dir / "native" / "src" / "studio_runtime_cuda.cu",
            pkg_dir / "native" / "build_native.bat",
            pkg_dir / "native" / "build_native.sh",
        ]
        for ep in expected_paths:
            assert ep.is_file(), f"Missing expected package file: {ep}"
        assert (pkg_dir / "memory").is_dir() and (pkg_dir / "growth").is_dir()
        assert "PolyForm Noncommercial License 1.0.0" in (pkg_dir / "LICENSE").read_text(encoding="utf-8")

        # Execute generated launch_model.py --self-test (verifies compiled C DLL/SO against Python oracle!)
        proc = subprocess.run(
            [sys.executable, "-B", str(pkg_dir / "launch_model.py"), "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"launch_model.py --self-test failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
        assert "LAUNCHER_SELF_TEST_PASS" in proc.stdout, proc.stdout
        print(f"[PASS 4/10] Packaged model + 0-warning C lib + launcher oracle:\n  " + proc.stdout.strip().replace("\n", "\n  "))

        # Also test Base-3 package launcher self-test!
        pkg_b3 = tmp / "packaged_qwen_b3_d2"
        package_converted_model(
            source_path=model_dir,
            package_dir=pkg_b3,
            base=3,
            precision_idx=1,
            device_target="ram",
            context_len=4096,
            ram_budget_mb=512,
        )
        proc3 = subprocess.run(
            [sys.executable, "-B", str(pkg_b3 / "launch_model.py"), "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc3.returncode == 0 and "LAUNCHER_SELF_TEST_PASS" in proc3.stdout, proc3.stdout + proc3.stderr
        print(f"[PASS 5/10] Base-3 RAM package + C oracle: {proc3.stdout.strip().splitlines()[-1]}")

        # 6. Read-only source guard + Cancel cleanup check
        guard_tripped = False
        try:
            package_converted_model(source_path=model_dir, package_dir=model_dir / "nested_bad")
        except ValueError as exc:
            guard_tripped = "Read-only guard" in str(exc)
        assert guard_tripped, "Read-only source guard failed to reject nested output!"

        cancel_ev = threading.Event()
        cancel_ev.set()
        cancel_out = tmp / "cancelled_run.lqs"
        cancelled = False
        try:
            convert_model_streaming(model_dir, cancel_out, base=5, precision_idx=4, cancel_event=cancel_ev)
        except ConversionCancelled:
            cancelled = True
        assert cancelled, "Cancel event did not abort conversion!"
        assert not cancel_out.exists(), "Cancelled run left output file behind!"
        leftover_tmps = list(tmp.glob(".cancelled_run.*.tmp"))
        assert not leftover_tmps, f"Cancelled run left temp files behind: {leftover_tmps}"
        print(f"[PASS 6/10] Read-only guard & Cancel cleanup OK | Peak RSS={pkg_rec['peak_rss_mb']} MB (< 1024 MB cap)")

        # 7. On-disk Base-5 & Base-3 seed verification (--verify-seed + --info)
        for label, pdir in (("Base-5", pkg_dir), ("Base-3", pkg_b3)):
            proc_vs = subprocess.run(
                [sys.executable, "-B", str(pdir / "launch_model.py"), "--verify-seed"],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc_vs.returncode == 0 and "SEED_VERIFY_PASS" in proc_vs.stdout, (
                f"{label} --verify-seed failed:\n{proc_vs.stdout}\n{proc_vs.stderr}"
            )
        proc_info = subprocess.run(
            [sys.executable, "-B", str(pkg_dir / "launch_model.py"), "--info"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_info.returncode == 0 and "Freed Space" in proc_info.stdout, proc_info.stdout + proc_info.stderr
        print("[PASS 7/10] Base-5 & Base-3 Seed Integrity (--verify-seed: SHA-256 + C DLL + on-disk .lqp oracle) PASS")

        # 8. Parameter Growth + Lucy Backprop-Free Local Learning + Base-5/Base-3 Radix Consolidation + Continual Memory
        from engine.continual_memory import ContinualMemoryBridge, ParameterGrowthBank
        from engine.low_ram_codec import sha256_file
        from engine.runtime_loader import (
            StudioArchiveReader,
            load_native_cpu_lib,
            run_packed_tensor_cpu_matvec,
        )

        cfg = json.loads((pkg_dir / "runtime_config.json").read_text(encoding="utf-8"))
        weights_file = pkg_dir / cfg["weights_file"]
        base_sha_before = sha256_file(weights_file)

        reader = StudioArchiveReader(weights_file)
        cpu_lib, _, _ = load_native_cpu_lib(pkg_dir / "native")
        assert cpu_lib is not None
        pt = reader.read_packed_tensor("model.layers.0.mlp.down_proj.weight")
        M, K = pt["rows"], pt["cols"]
        x_vec = [((i % 11) - 5) * 0.1 for i in range(K)]
        base_y = run_packed_tensor_cpu_matvec(cpu_lib, pt, x_vec)
        target_y = [v + 0.5 * (1.0 if (m % 2 == 0) else -1.0) for m, v in enumerate(base_y)]

        # 8a. Grow Shard #1 (LoRA rank=4): verify exact +rank*(M+K) params & 0.00e+00 zero-init birth
        gbank = ParameterGrowthBank(
            pkg_dir / "growth",
            base_param_count=reader.total_base_parameters(),
            base_orig_bytes=pkg_rec["orig_bytes"],
            base_packed_bytes=pkg_rec["output_bytes"],
        )
        s1 = gbank.grow_portable_shard(
            {"model.layers.0.mlp.down_proj": (M, K)},
            kind="lora_shard",
            rank=4,
            name="lucy_skill_1",
        )
        assert s1["param_count"] == 4 * (M + K), s1
        delta_birth = gbank.evaluate_portable_layer_delta("model.layers.0.mlp.down_proj", x_vec)
        assert max(abs(v) for v in delta_birth) == 0.0, f"Zero-init birth violated: {delta_birth[:4]}"

        # 8b. Lucy Backprop-Free Local Plasticity step strictly on Shard #1
        loc1 = gbank.train_local_plasticity_step(
            s1["shard_id"], "model.layers.0.mlp.down_proj", x_vec, base_y, target_y, lr=0.4
        )
        assert loc1["status"] == "LOCAL_COMMITTED", loc1
        assert loc1["loss_after"] < loc1["loss_before"], loc1

        # 8c. Freeze Shard #1 -> anti-forgetting seal + native Base-5 radix consolidation!
        gbank.freeze_shard(s1["shard_id"])
        blocked = False
        try:
            gbank.train_local_plasticity_step(
                s1["shard_id"], "model.layers.0.mlp.down_proj", x_vec, base_y, target_y, lr=0.4
            )
        except PermissionError:
            blocked = True
        assert blocked, "Frozen growth shard was not protected against modification!"
        b5_pack = gbank.pack_frozen_shard_to_radix(s1["shard_id"], base=5, digits=2)
        assert b5_pack["status"] == "RADIX_CONSOLIDATED" and b5_pack["base"] == 5, b5_pack

        # 8d. Grow Shard #2 (Physical Hidden Neuron Expansion: +6 brand-new SiLU neurons!)
        delta_after_s1 = gbank.evaluate_portable_layer_delta("model.layers.0.mlp.down_proj", x_vec)
        s2 = gbank.grow_portable_shard(
            {"model.layers.0.mlp.down_proj": (M, K)},
            kind="neuron_expansion",
            delta_hidden=6,
            name="lucy_neurons_2",
        )
        assert s2["param_count"] == 6 * (M + K), s2
        delta_birth_s2 = gbank.evaluate_portable_layer_delta("model.layers.0.mlp.down_proj", x_vec)
        assert max(abs(a - b) for a, b in zip(delta_after_s1, delta_birth_s2)) == 0.0, "Neuron expansion broke zero-init birth!"

        loc2 = gbank.train_local_plasticity_step(
            s2["shard_id"], "model.layers.0.mlp.down_proj", x_vec, base_y, target_y, lr=0.4
        )
        assert loc2["status"] == "LOCAL_COMMITTED" and loc2["loss_after"] < loc2["loss_before"], loc2

        # Also verify Base-3 frozen shard radix consolidation on the Base-3 seed package!
        gbank_b3 = ParameterGrowthBank(pkg_b3 / "growth")
        s_b3 = gbank_b3.grow_portable_shard({"model.layers.0.mlp.down_proj": (M, K)}, kind="lora_shard", rank=2, name="b3_skill")
        gbank_b3.freeze_shard(s_b3["shard_id"])
        b3_pack = gbank_b3.pack_frozen_shard_to_radix(s_b3["shard_id"], base=3, digits=3)
        assert b3_pack["status"] == "RADIX_CONSOLIDATED" and b3_pack["base"] == 3, b3_pack

        # 8e. Verify frozen SHA-256 seal, temporary shard rollback, disk reload parity, & immutable base .lqp
        ok_frozen, frozen_errs = gbank.verify_frozen_shards()
        assert ok_frozen, frozen_errs
        s3 = gbank.grow_portable_shard({"model.layers.0.mlp.down_proj": (M, K)}, kind="lora_shard", rank=2, name="temp_abort")
        assert gbank.summary()["shard_count"] == 3
        gbank.rollback_shard(s3["shard_id"])
        assert gbank.summary()["shard_count"] == 2

        delta_before_reload = gbank.evaluate_portable_layer_delta("model.layers.0.mlp.down_proj", x_vec)
        gbank_reloaded = ParameterGrowthBank(pkg_dir / "growth")
        delta_after_reload = gbank_reloaded.evaluate_portable_layer_delta("model.layers.0.mlp.down_proj", x_vec)
        assert max(abs(a - b) for a, b in zip(delta_before_reload, delta_after_reload)) == 0.0
        assert sha256_file(weights_file) == base_sha_before, "Base .lqp file was mutated during growth/learning!"

        # Re-run --verify-seed AFTER growth + local learning + radix consolidation!
        proc_vs_post = subprocess.run(
            [sys.executable, "-B", str(pkg_dir / "launch_model.py"), "--verify-seed"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_vs_post.returncode == 0 and "SEED_VERIFY_PASS" in proc_vs_post.stdout, proc_vs_post.stdout + proc_vs_post.stderr

        # 8f. ContinualMemoryBridge: teach + skip_idx UPDATE + regression rollback + persistence
        mem = ContinualMemoryBridge(pkg_dir / "memory")
        assert mem.teach("project_codename", "Lucy R22")["status"] == "COMMITTED"
        assert mem.teach("gpu_target", "RTX 4090")["status"] == "COMMITTED"
        assert mem.teach("codec_base", "Base-5 Quinary")["status"] == "COMMITTED"
        upd = mem.teach("codec_base", "Base-5 Quinary & Base-3 Ternary")
        assert upd["status"] == "COMMITTED" and upd["action"] == "UPDATE" and upd["skip_idx"] == 2, upd
        rb = mem.teach("gpu_target", "CORRUPT", extra_verifier=lambda _facts, _skip: False)
        assert rb["status"] == "ROLLED_BACK", rb
        mem_reloaded = ContinualMemoryBridge(pkg_dir / "memory")
        assert mem_reloaded.recall("gpu_target")[0]["value"] == "RTX 4090"
        assert mem_reloaded.recall("codec_base")[0]["value"] == "Base-5 Quinary & Base-3 Ternary"
        assert len(mem_reloaded.export_consolidation_pairs()) == 3

        gs = gbank_reloaded.summary()
        print(
            f"[PASS 8/10] Parameter Growth (+{gs['total_grown_params']:,} params, LoRA+Neurons, zero-init=0.00e+00) "
            f"+ Lucy Local Plasticity (loss {loc1['loss_before']:.4f}->{loc2['loss_after']:.4f}) "
            f"+ Base-5/Base-3 Radix Consolidation + Frozen Seal + Post-Growth Seed Verify PASS"
        )

        # 9. Cross-restart Session Continuity (anti-amnesia) + GPU proof harness CLI smoke test
        assert mem_reloaded.append_turn("Hi Lucy, remember my workshop beacon.", "I remember: Obsidian-Quinary-4090.") == 1
        assert mem_reloaded.append_turn("Let's keep growing Base-5.", "Ready—our Base-5 seed is sealed and intact.") == 2
        mem_restart = ContinualMemoryBridge(pkg_dir / "memory")
        restored_msgs = mem_restart.get_recent_turns(max_turns=4)
        assert len(restored_msgs) == 4 and "Obsidian-Quinary-4090" in restored_msgs[1]["content"], restored_msgs
        mem_restart.clear_turns()
        assert mem_restart.session_turn_count() == 0
        # Clearing conversation turns MUST NEVER erase taught continual-learning facts!
        assert len(mem_restart.list_facts()) == 3

        gpu_harness = STUDIO_ROOT / "tests" / "bench_seed_grow_learn_gpu.py"
        assert gpu_harness.is_file(), f"Missing GPU proof harness: {gpu_harness}"
        proc_gh = subprocess.run(
            [sys.executable, "-B", str(gpu_harness), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_gh.returncode == 0 and "--bases" in proc_gh.stdout, proc_gh.stdout + proc_gh.stderr
        print("[PASS 9/10] Cross-restart session continuity (anti-amnesia) + GPU Seed-Grow-Learn harness CLI PASS")

        # 10. Adversarial Foundation Hardening Stress Tests
        import ctypes as _ct

        # 10a. Non-128-multiple K tail test (K=100 and K=193) on compiled native C DLL for BOTH Base-5 & Base-3
        for K_tail in (100, 193):
            M_tail = 7
            gpr_tail = (K_tail + 127) // 128
            k_pad_tail = gpr_tail * 128
            x_tail = [math.sin(0.31 * c + 0.17) for c in range(K_tail)]
            scales_tail = [0.25 + 0.07 * ((r * gpr_tail + g) % 5) for r in range(M_tail) for g in range(gpr_tail)]
            x_c = (_ct.c_float * K_tail)(*x_tail)
            sc_c = (_ct.c_float * len(scales_tail))(*scales_tail)

            # Base-5 (D=2), LQP1 plane_row_bytes = k_pad // 2, x strictly length K_tail
            D_b5 = 2
            prb_b5 = k_pad_tail // 2
            packed_b5 = bytearray(M_tail * D_b5 * prb_b5)
            for idx_b in range(len(packed_b5)):
                lo = (idx_b * 3 + 1) % 5
                hi = (idx_b * 7 + 2) % 5
                packed_b5[idx_b] = (hi << 4) | lo
            y_b5_c = (_ct.c_float * M_tail)()
            rc_b5 = cpu_lib.studio_cpu_matvec_b5_g128(
                (_ct.c_uint8 * len(packed_b5)).from_buffer(packed_b5),
                sc_c,
                x_c,
                y_b5_c,
                M_tail,
                K_tail,
                D_b5,
            )
            assert rc_b5 == 0, f"Base-5 tail K={K_tail} failed rc={rc_b5}"
            worst_b5_tail = 0.0
            for r in range(M_tail):
                tot = 0.0
                for g in range(gpr_tail):
                    c0 = g * 128
                    c1 = min(c0 + 128, K_tail)
                    g_acc = 0.0
                    for c in range(c0, c1):
                        q = 0
                        for d_msb in range(D_b5):
                            bv = packed_b5[(r * D_b5 + d_msb) * prb_b5 + (c >> 1)]
                            nib = (bv & 0xF) if ((c & 1) == 0) else ((bv >> 4) & 0xF)
                            q = q * 5 + ((nib - 2) if nib <= 4 else 0)
                        g_acc += q * x_tail[c]
                    tot += g_acc * scales_tail[r * gpr_tail + g]
                worst_b5_tail = max(worst_b5_tail, abs(float(y_b5_c[r]) - tot))
            assert worst_b5_tail < 1e-4, f"Base-5 tail K={K_tail} diff={worst_b5_tail}"

            # Base-3 (D=3), LQP1 plane_row_bytes = k_pad // 4, x strictly length K_tail
            D_b3 = 3
            prb_b3 = k_pad_tail // 4
            packed_b3 = bytearray(M_tail * D_b3 * prb_b3)
            for idx_b in range(len(packed_b3)):
                t0 = (idx_b + 0) % 3
                t1 = (idx_b + 1) % 3
                t2 = (idx_b + 2) % 3
                t3 = (idx_b * 2) % 3
                packed_b3[idx_b] = t0 | (t1 << 2) | (t2 << 4) | (t3 << 6)
            y_b3_c = (_ct.c_float * M_tail)()
            rc_b3 = cpu_lib.studio_cpu_matvec_b3_g128(
                (_ct.c_uint8 * len(packed_b3)).from_buffer(packed_b3),
                sc_c,
                x_c,
                y_b3_c,
                M_tail,
                K_tail,
                D_b3,
            )
            assert rc_b3 == 0, f"Base-3 tail K={K_tail} failed rc={rc_b3}"
            trit_lut = (0, 1, -1, 0)
            worst_b3_tail = 0.0
            for r in range(M_tail):
                tot = 0.0
                for g in range(gpr_tail):
                    c0 = g * 128
                    c1 = min(c0 + 128, K_tail)
                    g_acc = 0.0
                    for c in range(c0, c1):
                        q = 0
                        for d_msb in range(D_b3):
                            code = (packed_b3[(r * D_b3 + d_msb) * prb_b3 + (c >> 2)] >> ((c & 3) * 2)) & 0x3
                            q = q * 3 + trit_lut[code]
                        g_acc += q * x_tail[c]
                    tot += g_acc * scales_tail[r * gpr_tail + g]
                worst_b3_tail = max(worst_b3_tail, abs(float(y_b3_c[r]) - tot))
            assert worst_b3_tail < 1e-4, f"Base-3 tail K={K_tail} diff={worst_b3_tail}"

        # 10b. Corrupted/invalid Base-5 nibbles (0x5..0xF) & Base-3 trit code 3 MUST clamp to 0.0f
        M_inv, K_inv = 4, 128
        x_inv = (_ct.c_float * K_inv)(*[1.25 + 0.01 * i for i in range(K_inv)])
        sc_inv = (_ct.c_float * M_inv)(*[2.0] * M_inv)
        # All nibbles in 0x5..0xF -> every Base-5 digit must decode to 0 -> y == 0.0
        bad_b5 = bytearray([(0x5 + (i % 11)) | ((0xF - (i % 11)) << 4) for i in range(M_inv * 2 * (K_inv // 2))])
        y_inv_b5 = (_ct.c_float * M_inv)()
        assert cpu_lib.studio_cpu_matvec_b5_g128(
            (_ct.c_uint8 * len(bad_b5)).from_buffer(bad_b5), sc_inv, x_inv, y_inv_b5, M_inv, K_inv, 2
        ) == 0
        assert max(abs(float(y_inv_b5[i])) for i in range(M_inv)) == 0.0, "Invalid Base-5 nibbles did not clamp to 0!"
        # All 2-bit trits == 3 (0xFF) -> every Base-3 digit must decode to 0 -> y == 0.0
        bad_b3 = bytearray([0xFF] * (M_inv * 2 * (K_inv // 4)))
        y_inv_b3 = (_ct.c_float * M_inv)()
        assert cpu_lib.studio_cpu_matvec_b3_g128(
            (_ct.c_uint8 * len(bad_b3)).from_buffer(bad_b3), sc_inv, x_inv, y_inv_b3, M_inv, K_inv, 2
        ) == 0
        assert max(abs(float(y_inv_b3[i])) for i in range(M_inv)) == 0.0, "Invalid Base-3 trit code 3 did not clamp to 0!"

        # 10c. Tampered Base-5 seed detection: 1-bit flip in .lqp MUST fail --verify-seed!
        tampered_seed_pkg = tmp / "tampered_seed_pkg"
        shutil.copytree(pkg_dir, tampered_seed_pkg)
        ts_cfg = json.loads((tampered_seed_pkg / "runtime_config.json").read_text(encoding="utf-8"))
        ts_weights = tampered_seed_pkg / ts_cfg["weights_file"]
        raw_w = bytearray(ts_weights.read_bytes())
        raw_w[len(raw_w) // 2] ^= 0x01
        ts_weights.write_bytes(bytes(raw_w))
        proc_ts = subprocess.run(
            [sys.executable, "-B", str(tampered_seed_pkg / "launch_model.py"), "--verify-seed"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_ts.returncode != 0 and "SEED_VERIFY_FAIL" in proc_ts.stdout, (
            f"Tampered Base-5 seed was NOT rejected!\nSTDOUT:{proc_ts.stdout}\nSTDERR:{proc_ts.stderr}"
        )

        # 10d. Tampered frozen growth shard detection: 1-byte flip in sealed shard MUST fail --verify-seed!
        tampered_shard_pkg = tmp / "tampered_shard_pkg"
        shutil.copytree(pkg_dir, tampered_shard_pkg)
        gman = json.loads((tampered_shard_pkg / "growth" / "growth_manifest.json").read_text(encoding="utf-8"))
        frozen_entries = [e for e in gman.get("shards", []) if e.get("frozen")]
        assert frozen_entries, "Expected at least one frozen shard in pkg_dir!"
        shard_file = tampered_shard_pkg / "growth" / frozen_entries[0]["weights_file"]
        shard_raw = bytearray(shard_file.read_bytes())
        shard_raw[-1] ^= 0x01
        shard_file.write_bytes(bytes(shard_raw))
        proc_tsh = subprocess.run(
            [sys.executable, "-B", str(tampered_shard_pkg / "launch_model.py"), "--verify-seed"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_tsh.returncode != 0 and "SEED_VERIFY_FAIL" in proc_tsh.stdout, (
            f"Tampered frozen shard was NOT rejected!\nSTDOUT:{proc_tsh.stdout}\nSTDERR:{proc_tsh.stderr}"
        )

        # 10e. Lossless Bit-Exact .lqs seed packaging + --verify-seed PASS
        pkg_lqs = tmp / "packaged_qwen_lossless_b5"
        package_converted_model(
            source_path=model_dir,
            package_dir=pkg_lqs,
            base=5,
            precision_idx=4,
            device_target="ram",
            context_len=4096,
            ram_budget_mb=512,
        )
        proc_lqs = subprocess.run(
            [sys.executable, "-B", str(pkg_lqs / "launch_model.py"), "--verify-seed"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_lqs.returncode == 0 and "SEED_VERIFY_PASS" in proc_lqs.stdout, (
            f"Lossless .lqs --verify-seed failed:\n{proc_lqs.stdout}\n{proc_lqs.stderr}"
        )

        # 10f. Power-loss / corrupt JSON recovery for continual_memory.json (.bak restore) & session_history.json
        corrupt_mem_dir = tmp / "corrupt_mem_test"
        shutil.copytree(pkg_dir / "memory", corrupt_mem_dir)
        (corrupt_mem_dir / "continual_memory.json").write_text("{broken_power_loss", encoding="utf-8")
        (corrupt_mem_dir / "session_history.json").write_text("{truncated_session", encoding="utf-8")
        recovered_mem = ContinualMemoryBridge(corrupt_mem_dir)
        assert len(recovered_mem.list_facts()) == 3, f"Failed to recover 3 facts from .bak: {recovered_mem.list_facts()}"
        assert recovered_mem.recall("gpu_target")[0]["value"] == "RTX 4090"
        assert recovered_mem.get_recent_turns(max_turns=4) == []
        assert recovered_mem.append_turn("After power cut", "Still intact.") == 1

        # 10g. Regression guards (Claude 2026-12-24 handoff):
        #  - NO -mavx2/-mfma flags in any build script (runtime CPUID FMV prevents SIGILL on non-AVX2 CPUs)
        #  - Dual-license commercial addendum preserved in LICENSE
        for bscript in (
            STUDIO_ROOT / "build_native_dlls.bat",
            STUDIO_ROOT / "build_native_libs.sh",
            pkg_dir / "native" / "build_native.bat",
            pkg_dir / "native" / "build_native.sh",
        ):
            btxt = bscript.read_text(encoding="utf-8")
            assert "-mavx2" not in btxt and "-mfma" not in btxt, f"Unsafe compile-time AVX2 flag found in {bscript}!"
        cpu_c_txt = (STUDIO_ROOT / "native_src" / "studio_runtime_cpu.c").read_text(encoding="utf-8")
        assert 'target("avx2,fma")' in cpu_c_txt and "__builtin_cpu_supports" in cpu_c_txt, "Missing runtime CPUID FMV!"
        lic_txt = (pkg_dir / "LICENSE").read_text(encoding="utf-8")
        assert "Dual-License Addendum" in lic_txt and "Commercial" in lic_txt, "Missing dual-license addendum in LICENSE!"
        assert "JonathanDavidWint@gmail.com" in lic_txt and "OperaJDW@gmail.com" in lic_txt, "Missing contact email in LICENSE!"
        assert "not legal advice" in lic_txt.lower(), "Missing AI-drafted disclaimer in LICENSE!"

        # 10h. Composite / Omni multimodal routing regression tests (Claude RTX 4090 Qwen2.5-Omni-3B findings)
        from engine.runtime_loader import (
            collect_text_growable_modules,
            resolve_text_config,
            resolve_text_lm,
            safe_get_input_embeddings,
            safe_get_output_embeddings,
        )
        from tests.bench_seed_grow_learn_gpu import _parse_bases_arg

        class _FakeTextCfg:
            hidden_size = 2048
            num_attention_heads = 16
            rope_theta = 1000000.0

        class _FakeOmniCfg:
            def get_text_config(self):
                return _FakeTextCfg()

        class _FakePacked:
            w_packed = True
            def add_lora_shard(self, *a, **k):
                return 0

        class _FakeThinker:
            lm_head = object()
            def get_output_embeddings(self):
                return self.lm_head
            def get_input_embeddings(self):
                return "embed_ok"
            def named_modules(self):
                return [
                    ("visual.blocks.0.attn.proj", _FakePacked()),
                    ("audio_tower.layers.0.fc1", _FakePacked()),
                    ("model.layers.0.mlp.down_proj", _FakePacked()),
                    ("model.layers.35.mlp.down_proj", _FakePacked()),
                ]

        class _FakeOmniRoot:
            def __init__(self):
                self.thinker = _FakeThinker()
            def get_input_embeddings(self):
                raise NotImplementedError("get_input_embeddings not auto-handled")
            def get_output_embeddings(self):
                raise NotImplementedError("get_output_embeddings not auto-handled")
            def named_modules(self):
                return [
                    ("thinker.model.layers.35.mlp.down_proj", _FakePacked()),
                    ("talker.model.layers.23.mlp.down_proj", _FakePacked()),
                    ("token2wav.vocoder.linear", _FakePacked()),
                ]

        assert resolve_text_config(_FakeOmniCfg()).hidden_size == 2048
        fake_omni = _FakeOmniRoot()
        tlm, pref = resolve_text_lm(fake_omni)
        assert tlm is fake_omni.thinker and pref == "thinker."
        assert safe_get_input_embeddings(fake_omni) is None  # degrades cleanly without raising NotImplementedError
        assert safe_get_output_embeddings(tlm) is fake_omni.thinker.lm_head
        assert safe_get_input_embeddings(tlm) == "embed_ok"
        text_mods = collect_text_growable_modules(fake_omni)
        assert list(text_mods.keys()) == [
            "thinker.model.layers.0.mlp.down_proj",
            "thinker.model.layers.35.mlp.down_proj",
        ], f"Non-text towers leaked into growable modules: {list(text_mods.keys())}"
        assert _parse_bases_arg(["5,3"]) == [5, 3] and _parse_bases_arg(["5", "3"]) == [5, 3]

        print(
            "[PASS 10/10] Adversarial Foundation Hardening (K=100/193 C DLL tails, invalid nibble/trit clamping, "
            "runtime CPUID FMV & zero -mavx2 flags, dual-license guard, Omni .thinker routing & tower filtering, "
            "1-bit seed & frozen shard tamper rejection, lossless .lqs seed verify, power-loss .bak recovery) PASS"
        )
        print("\nALL_STUDIO_PROTOTYPE_TESTS_PASS")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(run_all_tests())
