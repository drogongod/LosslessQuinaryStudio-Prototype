#!/usr/bin/env python3
"""
studio_gui.py — LosslessQuinaryStudio Prototype (Self-Contained 2-Tab Desktop GUI).
License: PolyForm Noncommercial License 1.0.0

Tab 1 — Convert & Package:
- Strictly read-only source picker (never modifies source weights).
- Base-3 (Ternary) vs Base-5 (Quinary) switch.
- 5-stop interactive slider from Ultra-Compact D=1 <-> Lossless Exact (ALL stops convert!).
- Memory target selector: CPU RAM / GPU VRAM / Hybrid Split + Context Length budget.
- Strict <= 1 GB Peak RAM conversion budget control + live OS Peak RSS telemetry.
- Progress bar + working Cancel button with atomic temporary file cleanup.
- Generates a complete self-contained output model folder containing weights, receipt,
  copied tokenizer/config, compiled DLL/SO + native C/CUDA source, Run_Model.bat launcher,
  and PolyForm Noncommercial 1.0.0 LICENSE.

Tab 2 — Chat, Memory & Growth (Zero-Torch Instant Inspector + Launcher):
- Opens any converted Base-5 / Base-3 model package folder (auto-populated after conversion).
- Displays live Seed integrity metadata, Base vs. Grown parameter counts, Shard status,
  Taught Memories (consolidated vs. pending sleep), Saved Turns, and Sleep Cycle count.
- Lets the user add new continual memories directly (Lucy-R22 skip_idx rollback-guarded).
- One-click actions: Launch Live Chat, Run Sleep Consolidation (--sleep-only), Verify Seed (--verify-seed).

WORK IN PROGRESS (see FINDINGS.md): the "Lossless Exact" stop is exact storage only. Today such a
copy is unpacked to 32-bit floats when it runs, so it needs more memory than the original model.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    HAS_TKINTER = True
except ImportError:  # Headless Linux without python3-tk
    tk = None  # type: ignore[assignment]
    filedialog = None  # type: ignore[assignment]
    messagebox = None  # type: ignore[assignment]
    ttk = None  # type: ignore[assignment]
    HAS_TKINTER = False

STUDIO_ROOT = Path(__file__).resolve().parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from engine.continual_memory import ContinualMemoryBridge, ParameterGrowthBank  # noqa: E402
from engine.low_ram_codec import (  # noqa: E402
    ConversionCancelled,
    DEFAULT_RAM_BUDGET_MB,
    SLIDER_STOPS,
    get_process_rss_mb,
    quick_scan_safetensors,
)
from engine.model_packager import package_converted_model  # noqa: E402


def inspect_model_package(pkg_dir: str | Path) -> Dict[str, Any]:
    """Read-only, zero-torch summary of a converted Base-3 / Base-5 model package."""
    pkg = Path(pkg_dir)
    cfg_path = pkg / "runtime_config.json"
    receipt_path = pkg / "weights" / "conversion_receipt.json"
    if not receipt_path.is_file():
        receipt_path = pkg / "conversion_receipt.json"
    launcher_path = pkg / "launch_model.py"

    if not pkg.is_dir() or not cfg_path.is_file():
        return {
            "valid": False,
            "package_dir": str(pkg),
            "error": "Not a converted model package (missing runtime_config.json).",
        }

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else {}

    growth_dir = pkg / "growth"
    memory_dir = pkg / "memory"
    growth_manifest_path = growth_dir / "growth_manifest.json"
    growth_summary: Dict[str, Any] = {
        "base_param_count": 0,
        "total_grown_params": 0,
        "total_effective_params": 0,
        "shard_count": 0,
        "active_shard_count": 0,
        "frozen_shard_count": 0,
        "freed_headroom_bytes": max(0, int(receipt.get("orig_bytes", 0)) - int(receipt.get("output_bytes", 0))),
        "shards": [],
    }
    if growth_manifest_path.is_file():
        try:
            bank = ParameterGrowthBank(
                growth_dir,
                base_orig_bytes=int(receipt.get("orig_bytes", 0)),
                base_packed_bytes=int(receipt.get("output_bytes", 0)),
            )
            growth_summary = bank.summary()
        except Exception:
            pass

    facts: List[dict] = []
    pending_facts: List[dict] = []
    sleep_cycles: List[dict] = []
    saved_turns = 0
    if memory_dir.is_dir():
        try:
            mem = ContinualMemoryBridge(memory_dir)
            facts = mem.list_facts()
            pending_facts = mem.unconsolidated_facts()
            sleep_cycles = mem.list_sleep_cycles()
            saved_turns = mem.session_turn_count()
        except Exception:
            pass

    return {
        "valid": True,
        "package_dir": str(pkg.resolve()),
        "launcher_exists": launcher_path.is_file(),
        "model_name": cfg.get("model_name", pkg.name),
        "base": cfg.get("base", "?"),
        "precision_label": cfg.get("precision_label", "?"),
        "default_device": cfg.get("default_device", "hybrid"),
        "weights_file": cfg.get("weights_file", ""),
        "output_bytes": int(receipt.get("output_bytes", 0)),
        "orig_bytes": int(receipt.get("orig_bytes", 0)),
        "output_sha256": str(receipt.get("output_sha256", "n/a")),
        "growth": growth_summary,
        "facts": facts,
        "fact_count": len(facts),
        "pending_sleep_count": len(pending_facts),
        "saved_turns": saved_turns,
        "sleep_cycle_count": len(sleep_cycles),
        "last_sleep": sleep_cycles[-1] if sleep_cycles else None,
    }


def compute_honest_preview(
    scan_info: Optional[dict],
    base: int,
    precision_idx: int,
    device_target: str,
    context_len: int,
) -> Dict[str, str]:
    """Compute honest, model-specific size, KV-cache, and speed preview strings (no hardcoded benchmarks)."""
    stop = SLIDER_STOPS[precision_idx]
    dev = device_target.upper()
    ctx = int(context_len)

    if not scan_info:
        return {
            "line1": f"Projected Weights: scan a .safetensors source first | Target: {dev} | KV cache: not measured (no model scanned)",
            "line2": f"Format/Speed: {stop['speed_hint']} | Emits: weights + Run_Model.bat + native DLL/SO + C/CUDA source + License",
            "warn": str(stop["warning"]) if stop["warning"] else "Bit-exact read-back verification (raw_bits_mismatch == 0) enforced before save.",
        }

    orig_bytes = int(scan_info["total_bytes"])
    lin_bytes = int(scan_info.get("linear_bytes", 0))
    lin_params = int(scan_info.get("linear_params", 0))
    non_lin_bytes = max(0, orig_bytes - lin_bytes)

    if stop["is_lossless"]:
        samp_key = "sampled_lossless_ratio_b3" if base == 3 else "sampled_lossless_ratio_b5"
        samp_ratio = scan_info.get(samp_key)
        if samp_ratio is not None:
            est_bytes = orig_bytes * float(samp_ratio)
            size_str = (
                f"{est_bytes/1e6:.1f} MB ({float(samp_ratio):.3f}x of {orig_bytes/1e6:.1f} MB, sampled from weights)"
                if orig_bytes < 1e9
                else f"{est_bytes/1e9:.2f} GB ({float(samp_ratio):.3f}x of {orig_bytes/1e9:.2f} GB, sampled from weights)"
            )
        else:
            size_str = "varies by model (lossless ratio not sampled)"
    else:
        digits = int(stop["digits_b3"] if base == 3 else stop["digits_b5"])
        bits_per_digit = 2 if base == 3 else 4
        # Exact packed bytes on linear layers: (D * bits_per_digit / 8 + 4 / 128) bytes per linear weight
        bytes_per_w = (digits * bits_per_digit) / 8.0 + (4.0 / 128.0)
        est_bytes = (lin_params * bytes_per_w) + non_lin_bytes
        ratio = est_bytes / max(1, orig_bytes)
        size_str = (
            f"{est_bytes/1e6:.1f} MB ({ratio:.3f}x of {orig_bytes/1e6:.1f} MB)"
            if orig_bytes < 1e9
            else f"{est_bytes/1e9:.2f} GB ({ratio:.3f}x of {orig_bytes/1e9:.2f} GB)"
        )

    kv_bpt = scan_info.get("kv_bytes_per_token")
    if kv_bpt is not None and int(kv_bpt) > 0:
        kv_bytes = int(kv_bpt) * ctx
        kv_str = (
            f"+{kv_bytes/1e6:.1f} MB BF16 KV @ {ctx} ctx"
            if kv_bytes < 1e9
            else f"+{kv_bytes/1e9:.2f} GB BF16 KV @ {ctx} ctx"
        )
    else:
        kv_str = f"KV @ {ctx} ctx: not measured (no config.json)"

    return {
        "line1": f"Projected Weights: {size_str} | Target: {dev} ({kv_str})",
        "line2": f"Format/Speed: {stop['speed_hint']} | Emits: weights + Run_Model.bat + native DLL/SO + C/CUDA source + License",
        "warn": str(stop["warning"]) if stop["warning"] else "Bit-exact read-back verification (raw_bits_mismatch == 0) enforced before save.",
    }


class StudioPrototypeApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("LosslessQuinaryStudio — Base-3 / Base-5 Packager, Live Chat & Sleep Consolidation")
        self.root.geometry("980x810")
        self.root.minsize(880, 720)

        self.source_var = tk.StringVar(value=os.environ.get("LOSSLESS_SOURCE_DIR", ""))
        default_out = str(STUDIO_ROOT / "exported_models" / "my_converted_model")
        self.output_var = tk.StringVar(value=default_out)
        self.base_var = tk.IntVar(value=5)
        self.precision_var = tk.IntVar(value=4)  # Default: Lossless Exact
        self.device_var = tk.StringVar(value="hybrid")
        self.context_var = tk.IntVar(value=4096)
        self.ram_cap_var = tk.IntVar(value=DEFAULT_RAM_BUDGET_MB)

        # Tab 2 variables (Chat, Memory & Growth)
        self.pkg_var = tk.StringVar(value=default_out)
        self.pkg_device_var = tk.StringVar(value="hybrid")
        self.teach_key_var = tk.StringVar(value="")
        self.teach_val_var = tk.StringVar(value="")

        self.scan_info: Optional[dict] = None
        self.cancel_event = threading.Event()
        self._busy = False
        self._pkg_busy = False

        self._build_ui()
        self._update_preview()
        self._refresh_package_view()
        self.root.after(1500, self._poll_rss)

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        # Header
        hdr = ttk.Frame(outer)
        hdr.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(hdr, text="LosslessQuinaryStudio — Base-3 / Base-5 Seed & Growth Workbench", font=("Segoe UI", 13, "bold")).pack(side=tk.LEFT)
        self.rss_label = ttk.Label(hdr, text="Live RSS: -- MB | SOURCE READ-ONLY", foreground="#0B6E4F", font=("Segoe UI", 9, "bold"))
        self.rss_label.pack(side=tk.RIGHT)

        # 2-Tab Notebook
        self.notebook = ttk.Notebook(outer)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_convert = ttk.Frame(self.notebook, padding=6)
        self.tab_chat = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_convert, text="  1. Convert & Package  ")
        self.notebook.add(self.tab_chat, text="  2. Chat, Memory & Growth  ")
        # Exact Egyptian engine (work in progress). Kept separate: a problem there must never stop the rest of the window.
        try:
            egypt_dir = str(Path(__file__).resolve().parent / "experimental" / "egyptian_base5")
            if egypt_dir not in sys.path:
                sys.path.append(egypt_dir)
            from studio_tab import EgyptTab
            self.tab_egypt = ttk.Frame(self.notebook, padding=6)
            self.egypt = EgyptTab(self.tab_egypt)
            self.notebook.add(self.tab_egypt, text="  3. Egyptian (exact)  ")
        except Exception as exc:
            print(f"Egyptian tab not available: {exc}")

        self._build_convert_tab(self.tab_convert)
        self._build_chat_memory_tab(self.tab_chat)

    def _build_convert_tab(self, parent: ttk.Frame) -> None:
        pad = {"padx": 6, "pady": 5}

        # 1. Source & Output Package Paths
        paths = ttk.LabelFrame(parent, text="1. Source Model (Read-Only) & Self-Contained Output Folder", padding=8)
        paths.pack(fill=tk.X, **pad)
        paths.columnconfigure(1, weight=1)

        ttk.Label(paths, text="Source (.safetensors):").grid(row=0, column=0, sticky=tk.W, pady=3)
        ttk.Entry(paths, textvariable=self.source_var).grid(row=0, column=1, sticky=tk.EW, padx=6, pady=3)
        b_src = ttk.Frame(paths)
        b_src.grid(row=0, column=2, sticky=tk.E)
        ttk.Button(b_src, text="Folder...", width=9, command=self._pick_source_dir).pack(side=tk.LEFT, padx=2)
        ttk.Button(b_src, text="File...", width=7, command=self._pick_source_file).pack(side=tk.LEFT, padx=2)

        ttk.Label(paths, text="Output Model Folder:").grid(row=1, column=0, sticky=tk.W, pady=3)
        ttk.Entry(paths, textvariable=self.output_var).grid(row=1, column=1, sticky=tk.EW, padx=6, pady=3)
        ttk.Button(paths, text="Browse...", width=17, command=self._pick_output_dir).grid(row=1, column=2, sticky=tk.E)

        self.scan_summary_var = tk.StringVar(value="Not scanned yet — pick a read-only .safetensors source folder or file to compute model-specific estimates.")
        ttk.Label(paths, textvariable=self.scan_summary_var, font=("Consolas", 9), foreground="#374151").grid(
            row=2, column=0, columnspan=2, sticky=tk.W, pady=(4, 0)
        )
        ttk.Button(paths, text="Scan Source (RO)", width=17, command=self._start_scan).grid(row=2, column=2, sticky=tk.E, pady=(4, 0))

        # 2. Base-3 / Base-5 Switch + Fidelity/Speed Slider + RAM/VRAM Target
        opts = ttk.LabelFrame(parent, text="2. Base Switch, Lossless <-> Fast Slider & Runtime Target", padding=8)
        opts.pack(fill=tk.X, **pad)

        row_base = ttk.Frame(opts)
        row_base.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row_base, text="Number Base:").pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(row_base, text="Base-3 (Ternary — Smallest Archive)", variable=self.base_var, value=3, command=self._update_preview).pack(side=tk.LEFT, padx=6)
        ttk.Radiobutton(row_base, text="Base-5 (Quinary — Fast Packed Runtime & Fewer Passes)", variable=self.base_var, value=5, command=self._update_preview).pack(side=tk.LEFT, padx=6)

        row_slider = ttk.Frame(opts)
        row_slider.pack(fill=tk.X, pady=4)
        ttk.Label(row_slider, text="Faster / Smaller").pack(side=tk.LEFT, padx=(0, 6))
        self.slider = tk.Scale(
            row_slider, from_=0, to=len(SLIDER_STOPS) - 1, orient=tk.HORIZONTAL,
            variable=self.precision_var, showvalue=False, command=lambda _v: self._update_preview(),
        )
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(row_slider, text="Lossless Exact (0 Diff)").pack(side=tk.LEFT, padx=(6, 0))

        self.banner_lbl = tk.Label(opts, text="", font=("Segoe UI", 9, "bold"), anchor=tk.W, padx=8, pady=5)
        self.banner_lbl.pack(fill=tk.X, pady=4)

        row_mem = ttk.Frame(opts)
        row_mem.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row_mem, text="Run Model In:").pack(side=tk.LEFT, padx=(0, 8))
        for val, lbl in (("ram", "CPU RAM"), ("vram", "GPU VRAM"), ("hybrid", "Hybrid Split (VRAM + RAM)")):
            ttk.Radiobutton(row_mem, text=lbl, variable=self.device_var, value=val, command=self._update_preview).pack(side=tk.LEFT, padx=6)

        ttk.Label(row_mem, text="   Context:").pack(side=tk.LEFT)
        ctx_cb = ttk.Combobox(row_mem, textvariable=self.context_var, state="readonly", width=7, values=[2048, 4096, 8192])
        ctx_cb.pack(side=tk.LEFT, padx=4)
        ctx_cb.bind("<<ComboboxSelected>>", lambda _e: self._update_preview())

        ttk.Label(row_mem, text="   Conv RAM Cap (MB):").pack(side=tk.LEFT)
        ttk.Spinbox(row_mem, from_=256, to=1024, increment=128, textvariable=self.ram_cap_var, width=6).pack(side=tk.LEFT, padx=4)

        # 3. Live Estimate & Package Contents
        est = ttk.LabelFrame(parent, text="3. Projected Output & Package Contents (Launcher + DLL + Source + License)", padding=8)
        est.pack(fill=tk.X, **pad)
        self.est_line1 = tk.StringVar()
        self.est_line2 = tk.StringVar()
        self.est_warn = tk.StringVar()
        ttk.Label(est, textvariable=self.est_line1, font=("Consolas", 9)).pack(anchor=tk.W, pady=1)
        ttk.Label(est, textvariable=self.est_line2, font=("Consolas", 9)).pack(anchor=tk.W, pady=1)
        ttk.Label(est, textvariable=self.est_warn, font=("Segoe UI", 9, "bold"), foreground="#B45309", wraplength=880).pack(anchor=tk.W, pady=(3, 0))

        # 4. Actions + Progress Bar
        act = ttk.Frame(parent)
        act.pack(fill=tk.X, **pad)
        self.convert_btn = ttk.Button(act, text="Convert & Build Self-Contained Model Folder", command=self._start_package)
        self.convert_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.cancel_btn = ttk.Button(act, text="Cancel", command=self._cancel_convert, state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.LEFT, padx=4)
        self.progress = ttk.Progressbar(act, mode="determinate", maximum=100.0)
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))

        # 5. Activity Log
        log_frame = ttk.LabelFrame(parent, text="Conversion & Packaging Log", padding=6)
        log_frame.pack(fill=tk.BOTH, expand=True, **pad)
        self.log_text = tk.Text(log_frame, height=10, font=("Consolas", 9), wrap=tk.WORD)
        sb = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

    def _build_chat_memory_tab(self, parent: ttk.Frame) -> None:
        pad = {"padx": 6, "pady": 5}

        # 1. Package Selector
        sel = ttk.LabelFrame(parent, text="1. Converted Model Package (Base-5 / Base-3 Seed + Growth + Memory)", padding=8)
        sel.pack(fill=tk.X, **pad)
        sel.columnconfigure(1, weight=1)

        ttk.Label(sel, text="Model Package Folder:").grid(row=0, column=0, sticky=tk.W, pady=3)
        ttk.Entry(sel, textvariable=self.pkg_var).grid(row=0, column=1, sticky=tk.EW, padx=6, pady=3)
        btns = ttk.Frame(sel)
        btns.grid(row=0, column=2, sticky=tk.E)
        ttk.Button(btns, text="Browse...", width=10, command=self._pick_package_dir).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="Refresh", width=9, command=self._refresh_package_view).pack(side=tk.LEFT, padx=2)

        # 2. Live Status Summary Cards
        info_box = ttk.LabelFrame(parent, text="2. Seed Integrity, Parameter Growth & Continual Memory Status", padding=8)
        info_box.pack(fill=tk.X, **pad)
        self.pkg_seed_var = tk.StringVar(value="Select a converted model package folder to inspect.")
        self.pkg_growth_var = tk.StringVar(value="Growth: --")
        self.pkg_mem_var = tk.StringVar(value="Memory: --")
        ttk.Label(info_box, textvariable=self.pkg_seed_var, font=("Consolas", 9, "bold"), foreground="#1E3A8A").pack(anchor=tk.W, pady=1)
        ttk.Label(info_box, textvariable=self.pkg_growth_var, font=("Consolas", 9)).pack(anchor=tk.W, pady=1)
        ttk.Label(info_box, textvariable=self.pkg_mem_var, font=("Consolas", 9)).pack(anchor=tk.W, pady=1)

        # 3. Action Controls
        ctrl = ttk.LabelFrame(parent, text="3. Live Chat, Autonomous Sleep Consolidation & Seed Verification", padding=8)
        ctrl.pack(fill=tk.X, **pad)
        row_act = ttk.Frame(ctrl)
        row_act.pack(fill=tk.X)
        ttk.Label(row_act, text="Runtime:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(row_act, textvariable=self.pkg_device_var, state="readonly", width=9, values=["hybrid", "vram", "ram"]).pack(side=tk.LEFT, padx=(0, 10))
        self.launch_chat_btn = ttk.Button(row_act, text="Launch Live Chat", command=self._launch_live_chat)
        self.launch_chat_btn.pack(side=tk.LEFT, padx=4)
        self.sleep_btn = ttk.Button(row_act, text="Run Sleep Consolidation", command=self._run_sleep_consolidation)
        self.sleep_btn.pack(side=tk.LEFT, padx=4)
        self.verify_seed_btn = ttk.Button(row_act, text="Verify Base-5/3 Seed", command=self._run_verify_seed)
        self.verify_seed_btn.pack(side=tk.LEFT, padx=4)
        self.seed_badge = tk.Label(row_act, text="UNCHECKED", font=("Segoe UI", 8, "bold"), bg="#E5E7EB", fg="#374151", padx=8, pady=3)
        self.seed_badge.pack(side=tk.RIGHT)

        # 4. Direct Memory Teaching (Lucy-R22 skip_idx guarded)
        teach_box = ttk.LabelFrame(parent, text="4. Teach Verified Continual Memory (Lucy-R22 skip_idx Rollback-Guarded)", padding=8)
        teach_box.pack(fill=tk.X, **pad)
        teach_box.columnconfigure(1, weight=1)
        teach_box.columnconfigure(3, weight=2)
        ttk.Label(teach_box, text="Key:").grid(row=0, column=0, sticky=tk.W, padx=(0, 4))
        ttk.Entry(teach_box, textvariable=self.teach_key_var).grid(row=0, column=1, sticky=tk.EW, padx=(0, 8))
        ttk.Label(teach_box, text="Value:").grid(row=0, column=2, sticky=tk.W, padx=(0, 4))
        ttk.Entry(teach_box, textvariable=self.teach_val_var).grid(row=0, column=3, sticky=tk.EW, padx=(0, 8))
        ttk.Button(teach_box, text="Remember Fact", command=self._add_memory_fact).grid(row=0, column=4, sticky=tk.E)

        # 5. Split Lower View: Memory List + Activity Log
        lower = ttk.PanedWindow(parent, orient=tk.VERTICAL)
        lower.pack(fill=tk.BOTH, expand=True, **pad)

        mem_frame = ttk.LabelFrame(lower, text="Verified Continual Memories (Consolidated vs. Pending Sleep)", padding=6)
        self.mem_text = tk.Text(mem_frame, height=7, font=("Consolas", 9), wrap=tk.WORD, state=tk.DISABLED)
        msb = ttk.Scrollbar(mem_frame, orient=tk.VERTICAL, command=self.mem_text.yview)
        self.mem_text.configure(yscrollcommand=msb.set)
        self.mem_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        msb.pack(side=tk.RIGHT, fill=tk.Y)
        lower.add(mem_frame, weight=1)

        chat_log_frame = ttk.LabelFrame(lower, text="Seed Verification, Sleep Consolidation & Launcher Output", padding=6)
        self.pkg_log_text = tk.Text(chat_log_frame, height=8, font=("Consolas", 9), wrap=tk.WORD)
        csb = ttk.Scrollbar(chat_log_frame, orient=tk.VERTICAL, command=self.pkg_log_text.yview)
        self.pkg_log_text.configure(yscrollcommand=csb.set)
        self.pkg_log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        csb.pack(side=tk.RIGHT, fill=tk.Y)
        lower.add(chat_log_frame, weight=1)

    def _log(self, msg: str) -> None:
        self.root.after(0, lambda m=msg: (self.log_text.insert(tk.END, m + "\n"), self.log_text.see(tk.END)))

    def _pkg_log(self, msg: str) -> None:
        self.root.after(0, lambda m=msg: (self.pkg_log_text.insert(tk.END, m + "\n"), self.pkg_log_text.see(tk.END)))

    def _poll_rss(self) -> None:
        try:
            if not self.root.winfo_exists():
                return
            cur_mb, pk_mb = get_process_rss_mb()
            self.rss_label.configure(text=f"Live RSS: {cur_mb:.0f} MB (Peak {pk_mb:.0f} MB) | SOURCE READ-ONLY")
            self.root.after(1500, self._poll_rss)
        except tk.TclError:
            pass

    def _pick_source_dir(self) -> None:
        d = filedialog.askdirectory(title="Select read-only .safetensors model folder")
        if d:
            self.source_var.set(d)
            self._start_scan()

    def _pick_source_file(self) -> None:
        f = filedialog.askopenfilename(title="Select read-only .safetensors file", filetypes=[("Safetensors", "*.safetensors")])
        if f:
            self.source_var.set(f)
            self._start_scan()

    def _pick_output_dir(self) -> None:
        d = filedialog.askdirectory(title="Select destination folder for new model package")
        if d:
            self.output_var.set(d)

    def _pick_package_dir(self) -> None:
        d = filedialog.askdirectory(title="Select converted model package folder (contains launch_model.py)")
        if d:
            self.pkg_var.set(d)
            self._refresh_package_view()

    def _update_preview(self) -> None:
        base = int(self.base_var.get())
        idx = int(self.precision_var.get())
        stop = SLIDER_STOPS[idx]
        dev = self.device_var.get().upper()
        ctx = int(self.context_var.get())

        if stop["is_lossless"]:
            self.banner_lbl.configure(text=f"EXACT LOSSLESS | Base-{base} G=16 | {stop['label']}", bg="#DCFCE7", fg="#166534")
        else:
            self.banner_lbl.configure(text=f"FAST PACKED RUNTIME | Base-{base} G=128 | {stop['label']}", bg="#DBEAFE", fg="#1E40AF")

        prev = compute_honest_preview(self.scan_info, base, idx, dev, ctx)
        self.est_line1.set(prev["line1"])
        self.est_line2.set(prev["line2"])
        self.est_warn.set(prev["warn"])

    def _start_scan(self) -> None:
        if self._busy:
            return
        src = self.source_var.get().strip()
        if not src:
            return
        self._busy = True
        self._log(f"[SCAN] Scanning read-only: {src}")

        def _worker() -> None:
            try:
                info = quick_scan_safetensors(src)
                self.scan_info = info
                msg = (
                    f"Scanned: {info['tensor_count']} tensors | {info['total_params']:,} params | "
                    f"{info['total_bytes']/1e9:.3f} GB | linear share {info['linear_share']*100:.1f}%"
                )
                def _ok() -> None:
                    self._busy = False
                    self.scan_summary_var.set(msg)
                    self._update_preview()
                    self._log(f"[SCAN PASS] {msg}")
                self.root.after(0, _ok)
            except Exception as exc:
                def _err(e: Exception = exc) -> None:
                    self._busy = False
                    self._log(f"[SCAN FAIL] {e}")
                self.root.after(0, _err)

        threading.Thread(target=_worker, daemon=True).start()

    def _cancel_convert(self) -> None:
        self.cancel_event.set()
        self._log("[CANCEL] Cancellation requested — finishing current chunk and cleaning temp files...")

    def _start_package(self) -> None:
        if self._busy:
            return
        src = self.source_var.get().strip()
        out_dir = self.output_var.get().strip()
        if not src or not out_dir:
            messagebox.showwarning("Paths Required", "Please choose both a read-only source model and an output folder.")
            return

        self.cancel_event.clear()
        self._busy = True
        self.convert_btn.configure(state=tk.DISABLED)
        self.cancel_btn.configure(state=tk.NORMAL)
        self.progress["value"] = 0.0

        base = int(self.base_var.get())
        p_idx = int(self.precision_var.get())
        device = self.device_var.get()
        ctx = int(self.context_var.get())
        ram_cap = max(256, min(1024, int(self.ram_cap_var.get())))

        def _prog(msg: str, frac: float) -> None:
            self._log(msg)
            self.root.after(0, lambda v=max(0.0, min(100.0, frac * 100.0)): self.progress.configure(value=v))

        def _worker() -> None:
            try:
                receipt = package_converted_model(
                    source_path=src,
                    package_dir=out_dir,
                    base=base,
                    precision_idx=p_idx,
                    device_target=device,
                    context_len=ctx,
                    ram_budget_mb=ram_cap,
                    cancel_event=self.cancel_event,
                    progress_cb=_prog,
                )
                def _done() -> None:
                    self._busy = False
                    self.convert_btn.configure(state=tk.NORMAL)
                    self.cancel_btn.configure(state=tk.DISABLED)
                    self.progress["value"] = 100.0
                    self._log(f"[PACKAGE READY] {receipt['package_dir']}")
                    self._log(f"  Receipt: {receipt['receipt_path']} | Peak RSS: {receipt['peak_rss_mb']} MB")
                    self.pkg_var.set(str(receipt["package_dir"]))
                    self.pkg_device_var.set(device)
                    self._refresh_package_view()
                self.root.after(0, _done)
            except ConversionCancelled:
                def _cancelled() -> None:
                    self._busy = False
                    self.convert_btn.configure(state=tk.NORMAL)
                    self.cancel_btn.configure(state=tk.DISABLED)
                    self.progress["value"] = 0.0
                    self._log("[CANCELLED] Cleanly aborted with 0 partial files left behind.")
                self.root.after(0, _cancelled)
            except Exception as exc:
                def _err(e: Exception = exc) -> None:
                    self._busy = False
                    self.convert_btn.configure(state=tk.NORMAL)
                    self.cancel_btn.configure(state=tk.DISABLED)
                    self._log(f"[ERROR] {type(e).__name__}: {e}")
                self.root.after(0, _err)

        threading.Thread(target=_worker, daemon=True).start()

    # -----------------------------------------------------------------------
    # Tab 2: Chat, Memory & Growth Actions
    # -----------------------------------------------------------------------

    def _refresh_package_view(self) -> None:
        info = inspect_model_package(self.pkg_var.get().strip())
        self.mem_text.configure(state=tk.NORMAL)
        self.mem_text.delete("1.0", tk.END)
        if not info.get("valid"):
            self.pkg_seed_var.set(f"No valid package selected ({info.get('error', '')})")
            self.pkg_growth_var.set("Growth: Convert a model on Tab 1 or browse to an existing exported package.")
            self.pkg_mem_var.set("Memory: --")
            self.mem_text.insert(tk.END, "No memories loaded yet.\n")
            self.mem_text.configure(state=tk.DISABLED)
            return

        g = info["growth"]
        sha_short = str(info["output_sha256"])[:16]
        self.pkg_seed_var.set(
            f"Seed: {info['model_name']} | Base-{info['base']} ({info['precision_label']}) | "
            f"{info['output_bytes']/1e6:.2f} MB | SHA-256: {sha_short}..."
        )
        self.pkg_growth_var.set(
            f"Growth: base={g.get('base_param_count', 0):,} | grown=+{g.get('total_grown_params', 0):,} | "
            f"shards={g.get('active_shard_count', 0)} active / {g.get('frozen_shard_count', 0)} frozen | "
            f"reclaimed={g.get('freed_headroom_bytes', 0)/1e6:.1f} MB"
        )
        last_sleep = info.get("last_sleep")
        last_sleep_txt = f"{last_sleep.get('status')} ({last_sleep.get('utc', '')[:19]})" if last_sleep else "none yet"
        self.pkg_mem_var.set(
            f"Memory: {info['fact_count']} facts ({info['pending_sleep_count']} pending sleep) | "
            f"{info['saved_turns']} saved turns | {info['sleep_cycle_count']} sleep cycles | last={last_sleep_txt}"
        )

        if not info["facts"]:
            self.mem_text.insert(tk.END, "(No verified continual memories stored yet — add one above or chat naturally!)\n")
        else:
            for i, f in enumerate(info["facts"], 1):
                rev = int(f.get("revision", 1))
                cons = int(f.get("consolidated_revision", 0)) >= rev
                badge = "CONSOLIDATED" if cons else "PENDING-SLEEP"
                self.mem_text.insert(tk.END, f"{i:2d}. [{badge}] {f['key']} = {f['value']}  (rev {rev})\n")
        self.mem_text.configure(state=tk.DISABLED)

    def _add_memory_fact(self) -> None:
        pkg = Path(self.pkg_var.get().strip())
        if not (pkg / "runtime_config.json").is_file():
            messagebox.showwarning("No Package", "Select a valid converted model package folder first.")
            return
        k = self.teach_key_var.get().strip()
        v = self.teach_val_var.get().strip()
        if not k or not v:
            messagebox.showwarning("Input Required", "Enter both a Key and a Value to remember.")
            return
        mem = ContinualMemoryBridge(pkg / "memory")
        res = mem.teach(k, v, source="studio_gui")
        self._pkg_log(
            f"[MEMORY {res['status']}] action={res['action']} key={res['key']!r} = {res.get('value', '')!r} "
            f"(total={res['fact_count']})"
        )
        if res.get("status") == "COMMITTED":
            self.teach_key_var.set("")
            self.teach_val_var.set("")
        self._refresh_package_view()

    def _run_package_subcommand(self, cli_args: List[str], label: str, update_seed_badge: bool = False) -> None:
        if self._pkg_busy:
            return
        pkg = Path(self.pkg_var.get().strip())
        launcher = pkg / "launch_model.py"
        if not launcher.is_file():
            messagebox.showwarning("Launcher Missing", f"Missing {launcher}. Select a converted model package folder.")
            return

        self._pkg_busy = True
        self.sleep_btn.configure(state=tk.DISABLED)
        self.verify_seed_btn.configure(state=tk.DISABLED)
        cmd = [sys.executable, str(launcher), *cli_args]
        self._pkg_log(f"[{label}] Running: {' '.join(cmd)}")

        def _worker() -> None:
            rc = 1
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(pkg),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._pkg_log(line.rstrip("\r\n"))
                rc = proc.wait()
            except Exception as exc:
                self._pkg_log(f"[{label} ERROR] {type(exc).__name__}: {exc}")

            def _finish() -> None:
                self._pkg_busy = False
                self.sleep_btn.configure(state=tk.NORMAL)
                self.verify_seed_btn.configure(state=tk.NORMAL)
                self._pkg_log(f"[{label}] Finished with exit code {rc}.")
                if update_seed_badge:
                    if rc == 0:
                        self.seed_badge.configure(text="SEED VERIFIED", bg="#DCFCE7", fg="#166534")
                    else:
                        self.seed_badge.configure(text="CHECK FAILED", bg="#FEE2E2", fg="#991B1B")
                self._refresh_package_view()

            self.root.after(0, _finish)

        threading.Thread(target=_worker, daemon=True).start()

    def _run_verify_seed(self) -> None:
        self._run_package_subcommand(["--verify-seed"], "VERIFY-SEED", update_seed_badge=True)

    def _run_sleep_consolidation(self) -> None:
        dev = self.pkg_device_var.get().strip() or "hybrid"
        self._run_package_subcommand(["--device", dev, "--sleep-only"], "SLEEP-CONSOLIDATE", update_seed_badge=True)

    def _launch_live_chat(self) -> None:
        pkg = Path(self.pkg_var.get().strip())
        launcher = pkg / "launch_model.py"
        if not launcher.is_file():
            messagebox.showwarning("Launcher Missing", f"Missing {launcher}. Select a converted model package folder.")
            return
        dev = self.pkg_device_var.get().strip() or "hybrid"
        cmd = [sys.executable, str(launcher), "--device", dev]
        try:
            if sys.platform == "win32":
                subprocess.Popen(cmd, cwd=str(pkg), creationflags=subprocess.CREATE_NEW_CONSOLE)
                self._pkg_log(f"[CHAT] Launched live chat console in new window: {' '.join(cmd)}")
            else:
                subprocess.Popen(cmd, cwd=str(pkg))
                self._pkg_log(f"[CHAT] Launched live chat process: {' '.join(cmd)}")
        except Exception as exc:
            self._pkg_log(f"[CHAT ERROR] {type(exc).__name__}: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser(description="LosslessQuinaryStudio Prototype GUI")
    ap.add_argument("--smoke-test", action="store_true", help="Verify imports & slider tables without opening a window")
    args = ap.parse_args()
    if args.smoke_test:
        print(
            f"STUDIO_PROTOTYPE_SMOKE_PASS stops={len(SLIDER_STOPS)} "
            f"default_ram_cap_mb={DEFAULT_RAM_BUDGET_MB} has_tk={HAS_TKINTER} tabs=2"
        )
        return 0
    if not HAS_TKINTER or tk is None:
        print("ERROR: tkinter is not installed in this Python environment. Install python3-tk or use standard Windows Python.")
        return 1
    root = tk.Tk()
    StudioPrototypeApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
