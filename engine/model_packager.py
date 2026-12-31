"""
model_packager.py — Generates a complete, self-contained portable model folder.

Given a read-only source model and user dial choices (Base-3/Base-5, Lossless..D=1,
Target=ram|vram|hybrid, Context Length, <=1 GB RAM cap), emits:

  <output_dir>/
    weights/
      model_b{3|5}_{mode}.{lqs|lqp}
      conversion_receipt.json
    model_files/           # Read-only copy of config.json, tokenizer*, generation_config, upstream LICENSE
    native/
      studio_runtime_cpu.{dll|so}     # Built from native/src/ if compiler found (or copied from Studio)
      studio_runtime_cuda.{dll|so}    # Built if nvcc present (or copied from Studio)
      src/
        studio_runtime_cpu.c
        studio_runtime_cuda.cu
      build_native.bat
      build_native.sh
    runtime_config.json    # Persists chosen RAM / VRAM / Hybrid target + context len + format
    launch_model.py        # Self-contained launcher with --device ram|vram|hybrid, --self-test, --verify
    Run_Model.bat          # Windows double-click launcher
    LICENSE                # PolyForm Noncommercial License 1.0.0
    THIRD_PARTY_NOTICES.txt
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from engine.low_ram_codec import (
    DEFAULT_RAM_BUDGET_MB,
    SLIDER_STOPS,
    convert_model_streaming,
    is_inside_or_equal,
)

STUDIO_ROOT = Path(__file__).resolve().parent.parent
NATIVE_SRC_DIR = STUDIO_ROOT / "native_src"
PREBUILT_NATIVE_DIR = STUDIO_ROOT / "native"

MODEL_SUPPORT_GLOBS = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.json",
    "chat_template.jinja",
)

UPSTREAM_LICENSE_NAMES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE", "NOTICE.txt")


def _try_compile_cpu_native(src_c: Path, out_dir: Path, log_cb: Optional[Callable[[str], None]] = None) -> Tuple[Optional[Path], str]:
    ext = ".dll" if sys.platform == "win32" else ".so"
    lib_name = f"studio_runtime_cpu{ext}" if sys.platform == "win32" else f"libstudio_runtime_cpu{ext}"
    out_lib = out_dir / lib_name

    # Check if Studio already has a prebuilt binary we can copy first
    prebuilt = PREBUILT_NATIVE_DIR / lib_name
    if prebuilt.is_file():
        shutil.copy2(prebuilt, out_lib)
        # A prebuilt studio_runtime_cpu.dll isn't always the fully static GCC/MinGW build
        # this function's own compile path produces (e.g. one built with clang-cl, which has
        # no static libomp on Windows and needs libomp.dll alongside it). Carry along any
        # sibling runtime DLL the prebuilt copy actually depends on, confirmed via real
        # execution: without this, the packaged copy linked fine but failed to *load*
        # ("Could not find module ... or one of its dependencies").
        for dep_name in ("libomp.dll",):
            dep = PREBUILT_NATIVE_DIR / dep_name
            if dep.is_file():
                shutil.copy2(dep, out_dir / dep_name)
        return out_lib, f"Copied prebuilt {lib_name}"

    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None, "No C compiler (gcc/clang) on PATH; source + build scripts shipped in native/src/."

    base_cmd = [cc, "-O3", "-Wall", "-Wextra", "-Werror", "-shared"]
    if sys.platform != "win32":
        base_cmd.append("-fPIC")

    # Compile WITHOUT -mavx2/-mfma on the command line: studio_runtime_cpu.c uses
    # GCC/Clang function multiversioning (__attribute__((target("avx2,fma"))))
    # with a runtime CPUID check (__builtin_cpu_supports), so ONE portable binary
    # runs fast on AVX2+FMA CPUs and never SIGILL-crashes on non-AVX2 CPUs/VMs.
    # On Windows (MinGW), -static is REQUIRED with -fopenmp so libgomp-1.dll /
    # libgcc_s_seh-1.dll / libwinpthread-1.dll are statically linked and the DLL
    # loads standalone on machines without MinGW on PATH.
    win_static = ["-static"] if sys.platform == "win32" else []
    win_tag = " -static" if sys.platform == "win32" else ""
    attempts = [
        ([*base_cmd, "-fopenmp", *win_static, str(src_c), "-o", str(out_lib), "-lm"], f"-O3 -fopenmp{win_tag} [runtime AVX2+FMA]"),
        ([*base_cmd, *win_static, str(src_c), "-o", str(out_lib), "-lm"], f"-O3{win_tag} [runtime AVX2+FMA]"),
    ]

    last_err = ""
    for cmd, flags_label in attempts:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            return out_lib, f"Compiled fresh with {Path(cc).name} ({flags_label} -Wall -Wextra -Werror, 0 warnings)"
        last_err = (proc.stderr or proc.stdout).strip()[:300]

    if log_cb:
        log_cb(f"[NATIVE CPU] Build skipped/failed: {last_err}")
    return None, f"Compile error: {last_err}"


def _try_compile_cuda_native(src_cu: Path, out_dir: Path, log_cb: Optional[Callable[[str], None]] = None) -> Tuple[Optional[Path], str]:
    ext = ".dll" if sys.platform == "win32" else ".so"
    lib_name = f"studio_runtime_cuda{ext}" if sys.platform == "win32" else f"libstudio_runtime_cuda{ext}"
    out_lib = out_dir / lib_name

    prebuilt = PREBUILT_NATIVE_DIR / lib_name
    if prebuilt.is_file():
        shutil.copy2(prebuilt, out_lib)
        return out_lib, f"Copied prebuilt {lib_name}"

    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None, "nvcc not found on PATH; CUDA source + multi-arch build script shipped in native/src/."

    cmd = [
        nvcc, "-O3",
        "-gencode", "arch=compute_80,code=sm_80",
        "-gencode", "arch=compute_86,code=sm_86",
        "-gencode", "arch=compute_89,code=sm_89",
        "-gencode", "arch=compute_89,code=compute_89",
        "--shared",
    ]
    if sys.platform == "win32":
        # Use "-MD" (not "/MD") so MSYS2 / Git Bash NEVER mangles "/MD" into a POSIX path;
        # MSVC cl.exe accepts "-MD" identically.
        cmd.extend(["-Xcompiler", "-MD"])
    else:
        cmd.extend(["-Xcompiler", "-fPIC"])
    cmd.extend([str(src_cu), "-o", str(out_lib)])

    # On Windows, if cl.exe is not yet on PATH, try initializing Visual Studio Build Tools via vswhere/vcvars64.bat
    if sys.platform == "win32" and not shutil.which("cl"):
        vcvars = None
        vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if vswhere.is_file():
            try:
                p_vs = subprocess.run(
                    [str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                    capture_output=True, text=True, check=False,
                )
                inst = p_vs.stdout.strip()
                if inst:
                    cand_vc = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                    if cand_vc.is_file():
                        vcvars = cand_vc
            except OSError:
                vcvars = None
        if vcvars is not None:
            nvcc_line = " ".join(f'"{a}"' if " " in str(a) else str(a) for a in cmd)
            proc = subprocess.run(
                ["cmd.exe", "/c", f'call "{vcvars}" >nul && {nvcc_line}'],
                capture_output=True, text=True,
            )
        else:
            proc = subprocess.run(cmd, capture_output=True, text=True)
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True)

    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()[:300]
        if log_cb:
            log_cb(f"[NATIVE CUDA] Build skipped/failed: {msg}")
        return None, f"CUDA compile skipped: {msg}"
    return out_lib, "Compiled multi-arch CUDA fatbin (sm_80/86/89 + PTX)"


def _render_generated_launcher() -> str:
    return r'''#!/usr/bin/env python3
"""
launch_model.py — Self-Contained Live Chat, Parameter Growth & Lucy Local-Learning Launcher.
Generated by LosslessQuinaryStudio. License: PolyForm Noncommercial License 1.0.0

Features:
  - Live HuggingFace Causal LM chat directly from .lqp (Base-3/Base-5) or .lqs (Lossless)
    with ZERO persistent BF16 weight copy for packed layers and native CPU/CUDA DLL decode.
  - True Parameter Growth (/grow): dynamically attach stackable zero-init LoRA shards or
    physical SiLU hidden-neuron expansion banks onto frozen compressed weights, plus /freeze
    for anti-forgetting stacking!
  - Lucy-style Backprop-Free Local Learning (/learn-local) & optional gradient step (/learn).
  - Persistent Continual Memory (/teach, /update, /recall, /forget, /memory, /consolidate)
    with Lucy-R22 transactional skip_idx rollback and optional --lucy-dir live Colony bridge.
  - Unified torch.inference_mode() chat decode (PyTorch CUDA Graph replay-safe).

CLI Flags:
  --device ram|vram|hybrid    Override default memory target from runtime_config.json
  --context-len N             Override context length (tokens)
  --max-new-tokens N          Max tokens per reply (default 256)
  --prompt TEXT               Run a single non-interactive prompt and exit
  --lucy-dir PATH             Optional path to lucy_r22/ folder for live ColonyMemory bridge
  --colony-path PATH          Optional Lucy colony JSON path
  --no-memory                 Disable continual memory injection for this run
  --self-test                 Verify native DLL/SO matvec accuracy against Python oracle
  --verify-archive            Read real .lqp tensors off disk & verify native DLL vs oracle
  --info                      Print package metadata, growth status, memory stats & exit
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shlex
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
RUNTIME_DIR = PKG_ROOT / "runtime"
if RUNTIME_DIR.is_dir() and str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

CONFIG_PATH = PKG_ROOT / "runtime_config.json"
RECEIPT_PATH = PKG_ROOT / "weights" / "conversion_receipt.json"
NATIVE_DIR = PKG_ROOT / "native"
MEMORY_DIR = PKG_ROOT / "memory"
GROWTH_DIR = PKG_ROOT / "growth"

from continual_memory import ContinualMemoryBridge, ParameterGrowthBank, verify_seed_integrity  # noqa: E402
from runtime_loader import (  # noqa: E402
    StudioArchiveReader,
    StudioLiveModel,
    diagnose_loaded_model_vs_reference,
    load_native_cpu_lib,
    verify_archive_matvec_on_disk,
)


def _load_cpu_lib():
    """Load bundled native CPU library with explicit Windows MinGW -static diagnostic on OSError."""
    lib, lib_path, note = load_native_cpu_lib(NATIVE_DIR)
    if lib is None and lib_path is not None:
        print(f"SELF_TEST_WARN: {note}")
    return lib, lib_path


def run_native_self_test(cfg: dict) -> int:
    """Verify the bundled native CPU library matches an exact Python reference on Base-3 & Base-5."""
    lib, lib_path = _load_cpu_lib()
    if lib is None:
        if lib_path is None:
            print("SELF_TEST_WARN: No compiled CPU native library found in native/. Run native/build_native.bat or build_native.sh first.")
        return 1

    abi = lib.studio_cpu_abi_version()
    assert abi == 100, f"Unexpected ABI version: {abi}"

    # Verify both Base-5 (D=2) and Base-3 (D=3) packed G=128 matvec kernels
    M, K = 4, 128
    x_vals = [((i % 13) - 6) * 0.25 for i in range(K)]
    x_arr = (ctypes.c_float * K)(*x_vals)
    y_arr = (ctypes.c_float * M)()

    for base, D, fn_name in ((5, 2, "studio_cpu_matvec_b5_g128"), (3, 3, "studio_cpu_matvec_b3_g128")):
        elems_per_byte = 4 if base == 3 else 2
        plane_row_bytes = K // elems_per_byte
        packed = bytearray(M * D * plane_row_bytes)
        scales = [0.125 * (r + 1) for r in range(M)]
        scales_arr = (ctypes.c_float * M)(*scales)
        ref_y = [0.0] * M

        max_q = (base ** D - 1) // 2
        half = base // 2
        for r in range(M):
            acc = 0.0
            for c in range(K):
                q = ((r * 17 + c * 5) % (2 * max_q + 1)) - max_q
                acc += (q * scales[r]) * x_vals[c]
                rem = q
                for d_lsb in range(D):
                    rm = rem % base
                    if rm > half:
                        rm -= base
                    rem = (rem - rm) // base
                    d_msb = (D - 1) - d_lsb
                    pb = (r * D + d_msb) * plane_row_bytes
                    if base == 3:
                        code = 0 if rm == 0 else (1 if rm > 0 else 2)
                        packed[pb + (c >> 2)] |= (code << ((c & 3) * 2))
                    else:
                        code = rm + 2
                        if (c & 1) == 0:
                            packed[pb + (c >> 1)] |= code
                        else:
                            packed[pb + (c >> 1)] |= (code << 4)
            ref_y[r] = acc

        packed_arr = (ctypes.c_uint8 * len(packed)).from_buffer(packed)
        fn = getattr(lib, fn_name)
        rc = fn(packed_arr, scales_arr, x_arr, y_arr, M, K, D)
        assert rc == 0, f"{fn_name} returned {rc}"
        max_diff = max(abs(float(y_arr[r]) - ref_y[r]) for r in range(M))
        assert max_diff < 1e-4, f"{fn_name} max_diff={max_diff} exceeded tolerance"
        print(f"[ORACLE PASS] {fn_name} (M={M}, K={K}, D={D}) max_abs_diff={max_diff:.2e}")

    print(f"LAUNCHER_SELF_TEST_PASS lib={lib_path.name} target={cfg.get('default_device')} base={cfg.get('base')}")
    return 0


def run_archive_verify(cfg: dict) -> int:
    weights_path = PKG_ROOT / cfg["weights_file"]
    res = verify_archive_matvec_on_disk(weights_path, NATIVE_DIR, max_tensors=4)
    if res["status"] == "NO_NATIVE_LIB":
        print(f"ARCHIVE_VERIFY_WARN: {res['message']}")
        return 1
    if res["status"] == "PASS_LOSSLESS_ONLY":
        print(
            f"ARCHIVE_VERIFY_PASS format={res['format']} tensors={res['tensor_count']} "
            f"base_params={res['base_param_count']:,} lib={res['native_lib']}"
        )
        return 0
    for ch in res["checked_tensors"]:
        print(
            f"[DISK ORACLE PASS] {ch['name']} shape={ch['shape']} Base-{ch['base']} D={ch['digits']} "
            f"max_abs_diff={ch['max_abs_diff']:.2e}"
        )
    print(
        f"ARCHIVE_VERIFY_PASS format={res['format']} checked={len(res['checked_tensors'])} "
        f"worst_abs_diff={res['worst_abs_diff']:.2e} base_params={res['base_param_count']:,}"
    )
    return 0


def run_seed_verify(cfg: dict, receipt: dict) -> int:
    """Verify the immutable Base-5 / Base-3 seed end-to-end: SHA-256 seal + native DLL + disk oracle + frozen shards."""
    weights_path = PKG_ROOT / cfg["weights_file"]
    seed_chk = verify_seed_integrity(
        weights_path,
        expected_sha256=receipt.get("output_sha256"),
        expected_base=cfg.get("base"),
    )
    if not seed_chk.get("sha_match"):
        print(f"SEED_VERIFY_FAIL: {seed_chk}")
        return 1
    rc_native = run_native_self_test(cfg)
    if rc_native != 0:
        return rc_native
    rc_arch = run_archive_verify(cfg)
    if rc_arch != 0:
        return rc_arch
    gbank = ParameterGrowthBank(GROWTH_DIR)
    ok_frozen, errs = gbank.verify_frozen_shards()
    if not ok_frozen:
        print(f"SEED_VERIFY_FAIL frozen shard integrity: {errs}")
        return 1
    print(
        f"SEED_VERIFY_PASS base={cfg.get('base')} format={receipt.get('format', cfg.get('precision_id'))} "
        f"sha256={seed_chk['actual_sha256'][:16]}... frozen_shards_ok=True"
    )
    return 0


def _print_help() -> None:
    print(
        "Interactive Commands:\n"
        "  /grow [rank=8] [layers=mlp|attn|all|top4] [kind=lora|neurons] [neurons=32] [name=exp1]\n"
        "                         Grow brand-new trainable parameters onto the frozen Base-3/5 core\n"
        "  /freeze                Freeze active growth shard(s) (anti-forgetting seal)\n"
        "  /pack-shards [base=5|3] [digits=2]\n"
        "                         Pack frozen FP32 growth shards natively into Base-5 or Base-3!\n"
        "  /shards                Show base vs grown parameter counts, shards & freed headroom\n"
        "  /seed                  Verify Base-5/Base-3 seed SHA-256 & frozen shard seals\n"
        "  /learn-local <prompt> => <target>\n"
        "                         Lucy-style BACKPROP-FREE local plasticity update on grown shard\n"
        "  /learn <prompt> => <target>\n"
        "                         Online AdamW update strictly on unfrozen grown parameters\n"
        "  /consolidate [local|grad]\n"
        "                         Distill taught memory facts into active grown parameters\n"
        "  /sleep [pack]          Run autonomous Sleep Consolidation (Lucy local plasticity -> freeze -> Base-5/3 pack -> verify seed)\n"
        "  /teach <key> = <fact>  Store/update a continual memory fact (skip_idx rollback-guarded)\n"
        "  /recall <query>        Query persistent continual memory\n"
        "  /forget <key>          Remove a fact from continual memory\n"
        "  /memory                List all persistent continual-learning facts & sleep status\n"
        "  /reset                 Clear saved conversation turns (keeps taught facts & grown params)\n"
        "  /help                  Show this command reference\n"
        "  /quit                  Auto-sleep unconsolidated memories (unless --no-auto-learn) & exit\n"
    )


def _handle_slash_command(
    raw: str,
    memory: ContinualMemoryBridge,
    live_model: StudioLiveModel | None,
    growth_bank: ParameterGrowthBank,
    history: list,
) -> bool:
    """Handle slash commands. Returns False if user asked to /quit."""
    parts = raw.strip().split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/quit", "/exit"):
        return False
    if cmd == "/help":
        _print_help()
        return True
    if cmd == "/reset":
        history.clear()
        memory.clear_turns()
        print("[CHAT] Cleared saved conversation turns (taught facts & grown parameters preserved).")
        return True
    if cmd == "/memory":
        facts = memory.list_facts()
        pending = memory.unconsolidated_facts()
        cycles = memory.list_sleep_cycles()
        print(
            f"[MEMORY] {len(facts)} fact(s) ({len(pending)} pending sleep) | "
            f"sleep_cycles={len(cycles)} | lucy_bridge={memory.lucy_status}"
        )
        for i, f in enumerate(facts, 1):
            rev = int(f.get("revision", 1))
            tag = "consolidated" if int(f.get("consolidated_revision", 0)) >= rev else "pending-sleep"
            print(f"  {i}. {f['key']} = {f['value']} (rev {rev}, {tag})")
        return True
    if cmd in ("/teach", "/update"):
        if "=" in arg:
            k, v = arg.split("=", 1)
        else:
            tokens = arg.split()
            if len(tokens) < 2:
                print("Usage: /teach <key> = <value>")
                return True
            k, v = " ".join(tokens[:2]), arg
        res = memory.teach(k, v)
        print(f"[MEMORY {res['status']}] action={res['action']} key={res['key']!r} total_facts={res['fact_count']}")
        return True
    if cmd == "/recall":
        hits = memory.recall(arg, top_k=5)
        if not hits:
            print("[MEMORY] No matching facts found.")
        for h in hits:
            print(f"  (score={h['score']}) {h['key']} = {h['value']}")
        return True
    if cmd == "/forget":
        ok = memory.forget(arg)
        print(f"[MEMORY] {'Removed' if ok else 'Not found'}: {arg!r}")
        return True
    if cmd == "/shards":
        s = (live_model.growth_bank if live_model else growth_bank).summary()
        print(
            f"[PARAMETER GROWTH] base={s['base_param_count']:,} | grown=+{s['total_grown_params']:,} "
            f"(+{s['growth_pct_of_base']:.4f}%) | effective_total={s['total_effective_params']:,}\n"
            f"  active_shards={s['active_shard_count']} frozen_shards={s['frozen_shard_count']} | "
            f"freed_headroom={s['freed_headroom_bytes']/1e6:.1f} MB remaining={s['remaining_headroom_bytes']/1e6:.1f} MB"
        )
        for sh in s["shards"]:
            tag = "FROZEN" if sh.get("frozen") else "ACTIVE"
            print(
                f"  - {sh['shard_id']} [{tag}] kind={sh['kind']} +{sh['param_count']:,} params "
                f"({sh['layer_count']} layers, steps={sh.get('train_steps', 0)})"
            )
        return True
    if cmd == "/grow":
        if live_model is None:
            print("[GROW] Live PyTorch model not loaded (install torch + transformers to grow live model layers).")
            return True
        kv = {}
        for tok in shlex.split(arg):
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k.lower()] = v
        kind_raw = kv.get("kind", "lora").lower()
        kind = "neuron_expansion" if kind_raw.startswith("neuron") else "lora_shard"
        rank = int(kv.get("rank", "8"))
        neurons = int(kv.get("neurons", kv.get("delta_hidden", "32")))
        layers = kv.get("layers", "mlp")
        name = kv.get("name", "growth")
        res = live_model.grow_parameters(
            kind=kind, rank=rank, delta_hidden=neurons, layers=layers, name=name
        )
        print(
            f"[GROW PASS] Created {res['shard_id']} ({res['kind']}) across {res['layers_grown']} layers: "
            f"+{res['added_params']:,} brand-new parameters (effective_total={res['total_effective_params']:,}, "
            f"zero-init birth=0.00e+00 perturbation)"
        )
        return True
    if cmd == "/freeze":
        if live_model is None:
            print("[FREEZE] Live PyTorch model not loaded.")
            return True
        ids = live_model.freeze_active_shards()
        print(f"[FREEZE] Sealed {len(ids)} shard(s) against forgetting: {ids}")
        return True
    if cmd == "/pack-shards":
        if live_model is None:
            print("[PACK-SHARDS] Live PyTorch model not loaded.")
            return True
        kv = {}
        for tok in shlex.split(arg):
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k.lower()] = v
        b_opt = int(kv["base"]) if "base" in kv else None
        d_opt = int(kv.get("digits", "2"))
        packed = live_model.pack_frozen_shards_to_radix(base=b_opt, digits=d_opt)
        if not packed:
            print("[PACK-SHARDS] No unpacked frozen shards found. Run /freeze first.")
        for pr in packed:
            print(
                f"[PACK-SHARDS PASS] {pr['shard_id']} -> Base-{pr['base']} D={pr['digits']} "
                f"({pr['old_bytes']/1e6:.2f} MB -> {pr['new_bytes']/1e6:.2f} MB, "
                f"ratio={pr['compression_ratio']}x, rel_l2={pr['rel_l2']})"
            )
        return True
    if cmd in ("/learn-local", "/learn"):
        if live_model is None:
            print("[LEARN] Live PyTorch model not loaded (install torch + transformers).")
            return True
        if "=>" not in arg:
            print(f"Usage: {cmd} <prompt> => <target>")
            return True
        p_txt, t_txt = [s.strip() for s in arg.split("=>", 1)]
        if cmd == "/learn-local":
            res = live_model.learn_local(p_txt, t_txt)
        else:
            res = live_model.learn_online(p_txt, t_txt)
        print(f"[LEARN {res.get('status')}] {res}")
        return True
    if cmd == "/consolidate":
        if live_model is None:
            print("[CONSOLIDATE] Live PyTorch model not loaded.")
            return True
        mode = "grad" if arg.lower().startswith("grad") else "local"
        res = live_model.consolidate_memory(memory, mode=mode)
        print(f"[CONSOLIDATE {res['status']}] mode={mode} facts={res['facts_consolidated']}")
        return True
    if cmd == "/sleep":
        if live_model is None:
            print("[SLEEP] Live PyTorch model not loaded.")
            return True
        force_pack = "pack" in arg.lower() or "force" in arg.lower()
        res = live_model.sleep_consolidate(memory, force_pack=force_pack)
        print(
            f"[SLEEP {res['status']}] facts={res.get('facts_consolidated', 0)} | "
            f"frozen={res.get('frozen_shards', [])} | packed={len(res.get('packed_shards', []))} | "
            f"seed={res.get('seed_status')}"
        )
        return True

    if cmd == "/seed":
        weights_path = PKG_ROOT / json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["weights_file"]
        receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8")) if RECEIPT_PATH.is_file() else {}
        chk = verify_seed_integrity(weights_path, expected_sha256=receipt.get("output_sha256"))
        ok_f, errs = (live_model.growth_bank if live_model else growth_bank).verify_frozen_shards()
        print(f"[SEED] status={chk['status']} sha256={chk.get('actual_sha256', 'n/a')[:16]}... frozen_shards_ok={ok_f}")
        if errs:
            print(f"  errors={errs}")
        return True

    print(f"Unknown command: {cmd}. Type /help for commands.")
    return True


def main() -> int:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8")) if RECEIPT_PATH.is_file() else {}

    ap = argparse.ArgumentParser(description=f"Launch {cfg.get('model_name', 'Converted Model')}")
    ap.add_argument("--device", choices=["ram", "vram", "hybrid"], default=cfg.get("default_device", "hybrid"))
    ap.add_argument("--context-len", type=int, default=int(cfg.get("context_len", 4096)))
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--prompt", type=str, default=None, help="Run a single non-interactive prompt and exit")
    ap.add_argument("--lucy-dir", type=str, default=None, help="Optional lucy_r22 directory for live Colony bridge")
    ap.add_argument("--colony-path", type=str, default=None, help="Optional Lucy colony JSON path")
    ap.add_argument("--no-memory", action="store_true", help="Disable continual memory context injection")
    ap.add_argument("--no-auto-learn", action="store_true", help="Disable automatic conversational fact capture & auto-sleep on exit")
    ap.add_argument("--byte-level", action="store_true", help="Force pure UTF-8 Byte-Level Language Model (BLM, V=256, zero BPE/subword) tokenizer")
    ap.add_argument("--sleep-only", action="store_true", help="Run Autonomous Sleep Consolidation (Lucy local plasticity -> freeze -> Base-5/3 pack -> verify seed) and exit")
    ap.add_argument("--fresh-session", action="store_true", help="Start without loading prior session turns (keeps taught facts)")
    ap.add_argument("--self-test", action="store_true", help="Verify bundled native DLL/SO against exact oracle")
    ap.add_argument("--verify-archive", action="store_true", help="Verify on-disk .lqp weights via native C DLL")
    ap.add_argument("--verify-seed", action="store_true", help="Verify Base-5/Base-3 seed SHA-256, native DLL, disk oracle & frozen shards")
    ap.add_argument("--diagnose-vs", type=str, default=None, metavar="ORIG_MODEL_DIR", help="Audit loaded buffers, raw params, logits & PPL directly against original HF model dir")
    ap.add_argument("--info", action="store_true", help="Show package metadata, growth & memory stats and exit")
    args = ap.parse_args()

    if args.self_test:
        return run_native_self_test(cfg)
    if args.verify_archive:
        return run_archive_verify(cfg)
    if args.verify_seed:
        return run_seed_verify(cfg, receipt)
    if args.diagnose_vs:
        rep = diagnose_loaded_model_vs_reference(PKG_ROOT, args.diagnose_vs, device_target=args.device)
        print(json.dumps(rep, indent=2))
        return 0 if (not rep["buffer_mismatches"] and not rep["param_mismatches"]) else 1

    weights_path = PKG_ROOT / cfg["weights_file"]
    reader = StudioArchiveReader(weights_path) if weights_path.is_file() else None
    base_params = reader.total_base_parameters() if reader else 0
    growth_bank = ParameterGrowthBank(
        GROWTH_DIR,
        base_param_count=base_params,
        base_orig_bytes=int(receipt.get("orig_bytes", 0)),
        base_packed_bytes=int(receipt.get("output_bytes", 0)),
    )
    memory = ContinualMemoryBridge(MEMORY_DIR, lucy_dir=args.lucy_dir, colony_path=args.colony_path)
    gs = growth_bank.summary()

    print("=" * 72)
    print(f"Model Package : {cfg.get('model_name')}")
    print(f"Format        : Base-{cfg.get('base')} | {cfg.get('precision_label')}")
    print(f"Weights File  : {cfg.get('weights_file')} ({receipt.get('output_bytes', 0)/1e6:.2f} MB)")
    print(f"SHA-256       : {receipt.get('output_sha256', 'n/a')}")
    print(f"Memory Target : {args.device.upper()} (context={args.context_len} tokens)")
    print(f"Parameters    : base={gs['base_param_count']:,} | grown=+{gs['total_grown_params']:,} | shards={gs['shard_count']}")
    print(f"Freed Space   : {gs['freed_headroom_bytes']/1e6:.2f} MB reclaimed for parameter growth")
    print(
        f"Continual Mem : {len(memory.list_facts())} facts ({len(memory.unconsolidated_facts())} pending sleep) | "
        f"{memory.session_turn_count()} saved turns | {len(memory.list_sleep_cycles())} sleep cycles | bridge={memory.lucy_status}"
    )
    print("=" * 72)

    if args.info:
        return 0

    rc = run_native_self_test(cfg)
    if rc != 0:
        return rc

    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        has_hf = True
    except ImportError:
        has_hf = False

    if not has_hf:
        print("Runtime note: Native DLL verified OK. Install torch + transformers to run full live chat, parameter growth & sleep consolidation.")
        return 0

    live_model = StudioLiveModel(
        PKG_ROOT,
        device_target=args.device,
        context_len=args.context_len,
        tokenizer_mode="byte" if args.byte_level else "auto",
    )

    if args.sleep_only:
        res = live_model.sleep_consolidate(memory, force_pack=True)
        print(
            f"[SLEEP-ONLY {res['status']}] consolidated={res.get('facts_consolidated', 0)} | "
            f"frozen={res.get('frozen_shards', [])} | packed={len(res.get('packed_shards', []))} | "
            f"seed={res.get('seed_status')}"
        )
        return 0 if res.get("seed_status") in ("SEED_INTACT", "PASS", "SKIPPED_IDLE") else 1

    history: list = [] if args.fresh_session else memory.get_recent_turns(max_turns=8)
    if history:
        print(f"[CONTINUITY] Restored {len(history) // 2} previous turn(s) from memory/session_history.json.")

    def _run_turn(user_text: str) -> None:
        if not args.no_memory and not args.no_auto_learn:
            learned = memory.auto_extract_and_teach(user_text)
            for item in learned:
                print(f"[AUTO-MEMORY] Remembered {item['key']!r} = {item['value']!r} (rev via {item['action']}, skip_idx guarded)")
        msgs = []
        if not args.no_memory:
            ctx = memory.build_context_block(user_text)
            if ctx:
                msgs.append({"role": "system", "content": ctx})
        msgs.extend(history[-16:])
        msgs.append({"role": "user", "content": user_text})
        reply, stats = live_model.generate_reply(msgs, max_new_tokens=args.max_new_tokens)
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply})
        if not args.no_memory:
            memory.append_turn(user_text, reply)
        print(f"\nAssistant> {reply}")
        print(
            f"  [{stats['generated_tokens']} tok @ {stats['decode_tok_s']} tok/s | "
            f"base={stats['base_params']:,} grown=+{stats['grown_params']:,} | "
            f"shards={stats['active_shards']} active / {stats['frozen_shards']} frozen]"
        )

    if args.prompt:
        _run_turn(args.prompt)
        return 0

    print("Live chat ready! Type /help for parameter growth (/grow), Lucy local learning (/learn-local), /sleep, and memory (/teach).")
    while True:
        try:
            prompt = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt.startswith("/"):
            if not _handle_slash_command(prompt, memory, live_model, live_model.growth_bank, history):
                break
            continue
        _run_turn(prompt)

    if not args.no_memory and not args.no_auto_learn:
        pending = memory.unconsolidated_facts()
        if pending:
            print(f"\n[AUTO-SLEEP] Consolidating {len(pending)} new/updated memory fact(s) into grown parameters before exit...")
            res = live_model.sleep_consolidate(memory)
            print(
                f"[AUTO-SLEEP {res['status']}] consolidated={res.get('facts_consolidated', 0)} | "
                f"frozen={res.get('frozen_shards', [])} | packed={len(res.get('packed_shards', []))} | "
                f"seed={res.get('seed_status')}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = json.dumps(payload, indent=2) + "\n"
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


def package_converted_model(
    source_path: str | Path,
    package_dir: str | Path,
    base: int = 5,
    precision_idx: int = 4,
    device_target: str = "hybrid",
    context_len: int = 4096,
    ram_budget_mb: int = DEFAULT_RAM_BUDGET_MB,
    tensor_filter: Optional[List[str]] = None,
    cancel_event: Optional[threading.Event] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> dict:
    """Convert a model under <=1 GB RAM and emit a self-contained portable model folder."""
    src = Path(source_path)
    pkg = Path(package_dir)
    if is_inside_or_equal(pkg, src):
        raise ValueError(f"Read-only guard: output package {pkg} cannot be inside or equal to source {src}")

    device_norm = device_target.lower().strip()
    if device_norm not in ("ram", "vram", "hybrid"):
        raise ValueError(f"Unsupported device_target: {device_target!r} (expected ram, vram, or hybrid)")

    stop = SLIDER_STOPS[precision_idx]
    ext = "lqs" if stop["is_lossless"] else "lqp"
    model_name = src.stem if src.is_file() else src.name
    safe_name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in model_name)

    weights_dir = pkg / "weights"
    model_files_dir = pkg / "model_files"
    native_dir = pkg / "native"
    native_src_out = native_dir / "src"
    runtime_out = pkg / "runtime"
    memory_dir = pkg / "memory"
    growth_dir = pkg / "growth"

    weights_dir.mkdir(parents=True, exist_ok=True)
    model_files_dir.mkdir(parents=True, exist_ok=True)
    native_src_out.mkdir(parents=True, exist_ok=True)
    runtime_out.mkdir(parents=True, exist_ok=True)
    memory_dir.mkdir(parents=True, exist_ok=True)
    growth_dir.mkdir(parents=True, exist_ok=True)

    weights_file = weights_dir / f"{safe_name}_b{base}_{stop['id']}.{ext}"

    # 1. Stream-convert weights under strict <= 1 GB RAM cap
    receipt = convert_model_streaming(
        source_path=src,
        output_file=weights_file,
        base=base,
        precision_idx=precision_idx,
        ram_budget_mb=ram_budget_mb,
        tensor_filter=tensor_filter,
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )

    # 2. Copy tokenizer / config / upstream LICENSE read-only from source folder (if folder)
    copied_support: List[str] = []
    copied_upstream_licenses: List[str] = []
    src_dir = src if src.is_dir() else src.parent
    for fname in MODEL_SUPPORT_GLOBS:
        cand = src_dir / fname
        if cand.is_file():
            shutil.copy2(cand, model_files_dir / fname)
            copied_support.append(fname)
    # If config.json declares custom HF `auto_map` code (e.g. MiniMind modeling_*.py),
    # copy local *.py files so offline loading with trust_remote_code=True works cleanly.
    cfg_src_path = src_dir / "config.json"
    if cfg_src_path.is_file():
        try:
            cfg_raw = json.loads(cfg_src_path.read_text(encoding="utf-8"))
            if isinstance(cfg_raw.get("auto_map"), dict) and cfg_raw["auto_map"]:
                for py_cand in sorted(src_dir.glob("*.py")):
                    if py_cand.is_file() and py_cand.name not in copied_support:
                        shutil.copy2(py_cand, model_files_dir / py_cand.name)
                        copied_support.append(py_cand.name)
        except (OSError, json.JSONDecodeError):
            pass
    for lname in UPSTREAM_LICENSE_NAMES:
        cand = src_dir / lname
        if cand.is_file():
            shutil.copy2(cand, model_files_dir / f"UPSTREAM_{lname}")
            copied_upstream_licenses.append(lname)

    # 2b. Copy standalone runtime modules into <package_dir>/runtime/ (100% self-contained!)
    engine_dir = STUDIO_ROOT / "engine"
    for mod_name in ("low_ram_codec.py", "continual_memory.py", "runtime_loader.py"):
        src_mod = engine_dir / mod_name
        if src_mod.is_file():
            shutil.copy2(src_mod, runtime_out / mod_name)

    # 3. Copy exact C & CUDA source code + build scripts + compile/copy native library
    cpu_src = NATIVE_SRC_DIR / "studio_runtime_cpu.c"
    cuda_src = NATIVE_SRC_DIR / "studio_runtime_cuda.cu"
    shutil.copy2(cpu_src, native_src_out / cpu_src.name)
    shutil.copy2(cuda_src, native_src_out / cuda_src.name)

    build_bat = (
        "@echo off\n"
        "setlocal\n"
        "echo Building portable standalone studio_runtime_cpu.dll [-O3 -fopenmp -static; runtime AVX2+FMA CPUID dispatch]...\n"
        "gcc -O3 -fopenmp -Wall -Wextra -Werror -shared -static \"%~dp0src\\studio_runtime_cpu.c\" -o \"%~dp0studio_runtime_cpu.dll\" -lm 2>nul || (\n"
        "  gcc -O3 -Wall -Wextra -Werror -shared -static \"%~dp0src\\studio_runtime_cpu.c\" -o \"%~dp0studio_runtime_cpu.dll\" -lm\n"
        ")\n"
        "where nvcc >nul 2>nul\n"
        "if errorlevel 1 (\n"
        "  echo nvcc not found; skipping optional CUDA DLL build.\n"
        "  exit /b 0\n"
        ")\n"
        "where cl >nul 2>nul\n"
        "if errorlevel 1 (\n"
        "  set \"VSWHERE=%ProgramFiles(x86)%\\Microsoft Visual Studio\\Installer\\vswhere.exe\"\n"
        "  if exist \"%VSWHERE%\" (\n"
        "    for /f \"usebackq tokens=*\" %%I in (`\"%VSWHERE%\" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (\n"
        "      if exist \"%%I\\VC\\Auxiliary\\Build\\vcvars64.bat\" call \"%%I\\VC\\Auxiliary\\Build\\vcvars64.bat\" >nul\n"
        "    )\n"
        "  )\n"
        ")\n"
        "echo Building multi-arch studio_runtime_cuda.dll [-Xcompiler -MD]...\n"
        "nvcc -O3 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 --shared -Xcompiler \"-MD\" \"%~dp0src\\studio_runtime_cuda.cu\" -o \"%~dp0studio_runtime_cuda.dll\"\n"
    )
    build_sh = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "DIR=\"$(cd \"$(dirname \"$0\")\" && pwd)\"\n"
        "gcc -O3 -fopenmp -Wall -Wextra -Werror -shared -fPIC \"$DIR/src/studio_runtime_cpu.c\" -o \"$DIR/libstudio_runtime_cpu.so\" -lm 2>/dev/null || \\\n"
        "  gcc -O3 -Wall -Wextra -Werror -shared -fPIC \"$DIR/src/studio_runtime_cpu.c\" -o \"$DIR/libstudio_runtime_cpu.so\" -lm\n"
        "if command -v nvcc >/dev/null 2>&1; then\n"
        "  nvcc -O3 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_89,code=compute_89 --shared -Xcompiler -fPIC \"$DIR/src/studio_runtime_cuda.cu\" -o \"$DIR/libstudio_runtime_cuda.so\"\n"
        "fi\n"
    )
    (native_dir / "build_native.bat").write_text(build_bat, encoding="utf-8")
    sh_p = native_dir / "build_native.sh"
    sh_p.write_text(build_sh, encoding="utf-8")
    try:
        sh_p.chmod(0o755)
    except OSError:
        pass

    log_only = (lambda m: progress_cb(m, 0.96)) if progress_cb else None
    cpu_lib, cpu_note = _try_compile_cpu_native(native_src_out / cpu_src.name, native_dir, log_only)
    cuda_lib, cuda_note = (None, "Skipped (RAM-only target)")
    if device_norm in ("vram", "hybrid"):
        cuda_lib, cuda_note = _try_compile_cuda_native(native_src_out / cuda_src.name, native_dir, log_only)

    # 4. Write runtime_config.json, launch_model.py, Run_Model.bat, LICENSE, THIRD_PARTY_NOTICES
    runtime_cfg = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "base": base,
        "precision_idx": precision_idx,
        "precision_id": stop["id"],
        "precision_label": stop["label"],
        "is_lossless": bool(stop["is_lossless"]),
        "digits": receipt["digits"],
        "group_size": receipt["group_size"],
        "default_device": device_norm,
        "context_len": int(context_len),
        "weights_file": f"weights/{weights_file.name}",
        "copied_model_files": copied_support,
        "native_cpu_lib": cpu_lib.name if cpu_lib else None,
        "native_cpu_status": cpu_note,
        "native_cuda_lib": cuda_lib.name if cuda_lib else None,
        "native_cuda_status": cuda_note,
        "continual_learning": {
            "enabled": True,
            "local_plasticity_supported": True,
            "memory_dir": "memory",
            "memory_file": "memory/continual_memory.json",
            "lucy_r22_bridge_supported": True,
            "skip_idx_rollback_guard": True,
        },
        "parameter_growth": {
            "enabled": True,
            "growth_dir": "growth",
            "manifest_file": "growth/growth_manifest.json",
            "kinds": ["lora_shard", "neuron_expansion"],
            "zero_init_function_preserving": True,
            "freed_headroom_bytes": max(0, int(receipt.get("orig_bytes", 0)) - int(receipt.get("output_bytes", 0))),
        },
        "license": "PolyForm-Noncommercial-1.0.0",
    }
    _write_json_atomic(pkg / "runtime_config.json", runtime_cfg)

    launcher_p = pkg / "launch_model.py"
    launcher_p.write_text(_render_generated_launcher(), encoding="utf-8")
    try:
        launcher_p.chmod(0o755)
    except OSError:
        pass

    run_bat = (
        "@echo off\n"
        "setlocal\n"
        "rem First choice: STUDIO_PYTHON, then the Python that made this package, then PATH.\n"
        "set \"PYEXE=%STUDIO_PYTHON%\"\n"
        f"if not defined PYEXE if exist \"{sys.executable}\" set \"PYEXE={sys.executable}\"\n"
        "if not defined PYEXE set \"PYEXE=python\"\n"
        f"\"%PYEXE%\" -X utf8 \"%~dp0launch_model.py\" --device {device_norm} --context-len {int(context_len)} %*\n"
        "pause\n"
    )
    (pkg / "Run_Model.bat").write_text(run_bat, encoding="utf-8")

    studio_license = STUDIO_ROOT / "LICENSE"
    if studio_license.is_file():
        shutil.copy2(studio_license, pkg / "LICENSE")

    notices = (
        "THIRD-PARTY NOTICES\n"
        "===================\n\n"
        "1. LosslessQuinaryStudio converter, native C/CUDA kernels, parameter-growth & continual-learning\n"
        "   runtime, and generated launcher:\n"
        "   Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).\n\n"
        "2. Converted model weights and copied tokenizer/config files:\n"
        "   Remain governed strictly by the original upstream model's license.\n"
        f"   Copied upstream license files: {copied_upstream_licenses or 'None found in source folder'}\n"
    )
    (pkg / "THIRD_PARTY_NOTICES.txt").write_text(notices, encoding="utf-8")

    # Save enriched conversion receipt inside weights/ atomically
    full_receipt = dict(receipt)
    full_receipt["package_dir"] = str(pkg.resolve())
    full_receipt["default_device"] = device_norm
    full_receipt["context_len"] = int(context_len)
    full_receipt["native_cpu_status"] = cpu_note
    full_receipt["native_cuda_status"] = cuda_note
    receipt_p = weights_dir / "conversion_receipt.json"
    _write_json_atomic(receipt_p, full_receipt)
    full_receipt["receipt_path"] = str(receipt_p.resolve())
    return full_receipt
