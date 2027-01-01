# Third-party notices

**Inside the ready-built engine files (Windows zip)**
- `egypt_engine.dll` is built with GCC / MinGW-w64 and contains parts of their runtime libraries (libgcc and libgomp: GPLv3 with the GCC Runtime Library Exception; winpthreads: MIT and BSD; MinGW-w64 runtime: public domain and permissive licenses).
- `egypt_card.dll` is built with the NVIDIA CUDA toolkit and contains the CUDA static runtime. This software contains source code provided by NVIDIA Corporation. It is used under the NVIDIA CUDA toolkit license.

**Inside the ready-to-run program (the `runtime` folder of the Windows zip)**
- Python (PSF License) with Tcl/Tk, OpenSSL, libffi, SQLite, bzip2, expat, xz and zlib, started by the PyInstaller bootloader (GPLv2 with an exception that allows any program to be packed with it), and the Microsoft Visual C++ runtime.
- NumPy (BSD-3-Clause) with OpenBLAS, Transformers, Tokenizers, safetensors and huggingface-hub (Apache-2.0), Jinja2 (BSD-3-Clause), and the packages they need. Their license texts are in `runtime/licenses`.

**Downloaded by the installer, not included here**
- NumPy (BSD-3-Clause), Transformers (Apache-2.0), Jinja2 (BSD-3-Clause), and the packages they need.

**Models** are not part of this software and keep their own licenses. Qwen is a trademark of Alibaba Cloud, Gemma of Google, NVIDIA and CUDA of NVIDIA. This project is not connected with or endorsed by any of them.
