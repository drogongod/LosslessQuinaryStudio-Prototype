#!/usr/bin/env python3
"""
studio_gui.py — LosslessQuinaryStudio Prototype (Self-Contained Desktop GUI).
License: PolyForm Noncommercial License 1.0.0

Features:
- Strictly read-only source picker (never modifies source weights).
- Base-3 (Ternary) vs Base-5 (Quinary) switch.
- 5-stop interactive slider from Ultra-Compact D=1 <-> Lossless Exact (ALL stops convert!).
- Memory target selector: CPU RAM / GPU VRAM / Hybrid Split + Context Length budget.
- Strict <= 1 GB Peak RAM conversion budget control + live OS Peak RSS telemetry.
- Progress bar + working Cancel button with atomic temporary file cleanup.
- Generates a complete self-contained output model folder containing weights, receipt,
  copied tokenizer/config, compiled DLL/SO + native C/CUDA source, Run_Model.bat launcher,
  and PolyForm Noncommercial 1.0.0 LICENSE.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path
from typing import Optional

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

from engine.low_ram_codec import (  # noqa: E402
    ConversionCancelled,
    DEFAULT_RAM_BUDGET_MB,
    SLIDER_STOPS,
    get_process_rss_mb,
    quick_scan_safetensors,
)
from engine.model_packager import package_converted_model  # noqa: E402


class StudioPrototypeApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("LosslessQuinaryStudio Prototype — Base-3 / Base-5 <=1 GB Packager")
        self.root.geometry("940x760")
        self.root.minsize(840, 680)

        self.source_var = tk.StringVar(value=os.environ.get("LOSSLESS_SOURCE_DIR", ""))
        self.output_var = tk.StringVar(value=str(STUDIO_ROOT / "exported_models" / "my_converted_model"))
        self.base_var = tk.IntVar(value=5)
        self.precision_var = tk.IntVar(value=4)  # Default: Lossless Exact
        self.device_var = tk.StringVar(value="hybrid")
        self.context_var = tk.IntVar(value=4096)
        self.ram_cap_var = tk.IntVar(value=DEFAULT_RAM_BUDGET_MB)

        self.scan_info: Optional[dict] = None
        self.cancel_event = threading.Event()
        self._busy = False

        self._build_ui()
        self._update_preview()
        self.root.after(1500, self._poll_rss)

    def _build_ui(self) -> None:
        pad = {"padx": 10, "pady": 5}
        outer = ttk.Frame(self.root, padding=10)
        outer.pack(fill=tk.BOTH, expand=True)

        # Header
        hdr = ttk.Frame(outer)
        hdr.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(hdr, text="LosslessQuinaryStudio — Working Prototype", font=("Segoe UI", 14, "bold")).pack(side=tk.LEFT)
        self.rss_label = ttk.Label(hdr, text="Live RSS: -- MB | SOURCE READ-ONLY", foreground="#0B6E4F", font=("Segoe UI", 9, "bold"))
        self.rss_label.pack(side=tk.RIGHT)

        # 1. Source & Output Package Paths
        paths = ttk.LabelFrame(outer, text="1. Source Model (Read-Only) & Self-Contained Output Folder", padding=8)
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

        self.scan_summary_var = tk.StringVar(value="Not scanned yet (using 6.8 GB 3B example baseline until you pick a source).")
        ttk.Label(paths, textvariable=self.scan_summary_var, font=("Consolas", 9), foreground="#374151").grid(
            row=2, column=0, columnspan=2, sticky=tk.W, pady=(4, 0)
        )
        ttk.Button(paths, text="Scan Source (RO)", width=17, command=self._start_scan).grid(row=2, column=2, sticky=tk.E, pady=(4, 0))

        # 2. Base-3 / Base-5 Switch + Fidelity/Speed Slider + RAM/VRAM Target
        opts = ttk.LabelFrame(outer, text="2. Base Switch, Lossless <-> Fast Slider & Runtime Target", padding=8)
        opts.pack(fill=tk.X, **pad)

        row_base = ttk.Frame(opts)
        row_base.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row_base, text="Number Base:").pack(side=tk.LEFT, padx=(0, 10))
        ttk.Radiobutton(row_base, text="Base-3 (Ternary — Smallest Lossless Archive)", variable=self.base_var, value=3, command=self._update_preview).pack(side=tk.LEFT, padx=6)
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
        est = ttk.LabelFrame(outer, text="3. Projected Output & Package Contents (Launcher + DLL + Source + License)", padding=8)
        est.pack(fill=tk.X, **pad)
        self.est_line1 = tk.StringVar()
        self.est_line2 = tk.StringVar()
        self.est_warn = tk.StringVar()
        ttk.Label(est, textvariable=self.est_line1, font=("Consolas", 9)).pack(anchor=tk.W, pady=1)
        ttk.Label(est, textvariable=self.est_line2, font=("Consolas", 9)).pack(anchor=tk.W, pady=1)
        ttk.Label(est, textvariable=self.est_warn, font=("Segoe UI", 9, "bold"), foreground="#B45309", wraplength=880).pack(anchor=tk.W, pady=(3, 0))

        # 4. Actions + Progress Bar
        act = ttk.Frame(outer)
        act.pack(fill=tk.X, **pad)
        self.convert_btn = ttk.Button(act, text="Convert & Build Self-Contained Model Folder", command=self._start_package)
        self.convert_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.cancel_btn = ttk.Button(act, text="Cancel", command=self._cancel_convert, state=tk.DISABLED)
        self.cancel_btn.pack(side=tk.LEFT, padx=4)
        self.progress = ttk.Progressbar(act, mode="determinate", maximum=100.0)
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(10, 0))

        # 5. Activity Log
        log_frame = ttk.LabelFrame(outer, text="Conversion & Packaging Log", padding=6)
        log_frame.pack(fill=tk.BOTH, expand=True, **pad)
        self.log_text = tk.Text(log_frame, height=11, font=("Consolas", 9), wrap=tk.WORD)
        sb = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=sb.set)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

    def _log(self, msg: str) -> None:
        self.root.after(0, lambda m=msg: (self.log_text.insert(tk.END, m + "\n"), self.log_text.see(tk.END)))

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

    def _update_preview(self) -> None:
        base = int(self.base_var.get())
        idx = int(self.precision_var.get())
        stop = SLIDER_STOPS[idx]
        dev = self.device_var.get().upper()
        ctx = int(self.context_var.get())

        orig_bytes = self.scan_info["total_bytes"] if self.scan_info else int(6.794e9)
        lin_share = self.scan_info["linear_share"] if self.scan_info else 0.82
        ratio_lin = float(stop["ratio_b3"] if base == 3 else stop["ratio_b5"])
        est_bytes = orig_bytes * (ratio_lin if stop["is_lossless"] else (lin_share * ratio_lin + (1.0 - lin_share)))
        kv_gb = (ctx / 4096.0) * 0.45

        if stop["is_lossless"]:
            self.banner_lbl.configure(text=f"EXACT LOSSLESS | Base-{base} G=16 | {stop['label']}", bg="#DCFCE7", fg="#166534")
        else:
            self.banner_lbl.configure(text=f"FAST PACKED RUNTIME | Base-{base} G=128 | {stop['label']}", bg="#DBEAFE", fg="#1E40AF")

        self.est_line1.set(
            f"Projected Weights: {est_bytes/1e9:.2f} GB ({est_bytes/max(1,orig_bytes):.3f}x of {orig_bytes/1e9:.2f} GB) "
            f"| Target: {dev} (+~{kv_gb:.2f} GB KV @ {ctx} ctx)"
        )
        self.est_line2.set(
            f"Speed/Behavior: {stop['speed_hint']} | Emits: weights + Run_Model.bat + native DLL/SO + C/CUDA source + PolyForm NC License"
        )
        self.est_warn.set(str(stop["warning"]) if stop["warning"] else "Bit-exact read-back verification (raw_bits_mismatch == 0) enforced before save.")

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


def main() -> int:
    ap = argparse.ArgumentParser(description="LosslessQuinaryStudio Prototype GUI")
    ap.add_argument("--smoke-test", action="store_true", help="Verify imports & slider tables without opening a window")
    args = ap.parse_args()
    if args.smoke_test:
        print(
            f"STUDIO_PROTOTYPE_SMOKE_PASS stops={len(SLIDER_STOPS)} "
            f"default_ram_cap_mb={DEFAULT_RAM_BUDGET_MB} has_tk={HAS_TKINTER}"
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
