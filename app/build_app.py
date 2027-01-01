# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Builds the two .exe files for the Windows zip into dist/app (needs PyInstaller). PyTorch is left out on purpose: only MAKING Small and Tiny needs it."""
import glob, importlib.metadata as md, os, re, shutil, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'dist', 'app')
PARTS = ['numpy', 'transformers', 'tokenizers', 'jinja2']
LEAVE = ['torch', 'torchvision', 'torchaudio', 'tensorflow', 'jax', 'flax', 'scipy', 'pandas', 'matplotlib', 'sklearn', 'cv2', 'PIL', 'IPython', 'pytest', 'numba', 'pyarrow', 'datasets',
         'accelerate', 'bitsandbytes', 'peft', 'sentencepiece', 'tiktoken', 'librosa', 'soundfile', 'av', 'onnx', 'onnxruntime', 'PyQt5', 'PySide6', 'setuptools', 'pip', 'sympy', 'h5py', 'numpy.f2py.tests', 'pygame',
         # only used if they happen to be installed
         'aiohttp', 'orjson', 'pydantic', 'pydantic_core', 'psutil', 'win32api', 'win32con', 'pywintypes', 'pythoncom', 'win32com', 'pytz', 'zstandard', 'jiter', 'h2', 'httpx2', 'httpcore2', 'readline', 'pyreadline3',
         'yarl', 'multidict', 'frozenlist', 'propcache', 'brotli', 'semantic_version', 'tzdata', 'attr', 'openai', 'gradio', 'fastapi', 'starlette', 'uvicorn']


def needed():
    """The packages above and everything they say they need."""
    found, todo = {}, list(PARTS)
    while todo:
        name = re.sub(r'[-_.]+', '-', todo.pop()).lower()
        if name in found:
            continue
        try:
            d = md.distribution(name)
        except md.PackageNotFoundError:
            continue
        found[name] = d
        todo += [re.match(r'[\w.-]+', r)[0] for r in d.requires or [] if 'extra ==' not in r]
    return found


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    work = os.path.join(ROOT, 'dist', 'work')
    have = needed()
    modules = sorted(m for m in sys.stdlib_module_names if not m.startswith('_') and m not in ('nis', 'ossaudiodev', 'spwd', 'syslog', 'crypt', 'grp', 'pwd', 'fcntl', 'termios', 'tty', 'pty', 'resource', 'readline', 'curses', 'antigravity', 'this', 'idlelib', 'turtledemo', 'lib2to3', 'test', 'nt', 'posix'))
    parts = os.path.join(sys.prefix, 'Library', 'bin')      # a conda Python keeps some of its own .dll files here
    os.environ['PATH'] = parts + os.pathsep + os.environ['PATH']
    args = []
    for m in modules + ['numpy', 'tokenizers', 'jinja2', 'tkinter.ttk', 'tkinter.filedialog', 'concurrent.futures', 'multiprocessing.pool', 'importlib.metadata', 'unittest.mock', 'xml.etree.ElementTree']:
        args += ['--hidden-import', m]
    for name in have:
        args += ['--copy-metadata', name]
        if name not in ('numpy', 'transformers', 'typer', 'rich', 'pygments'):
            top = {f.parts[0] for f in have[name].files or [] if f.suffix == '.py' and len(f.parts) > 1 and f.parts[0].isidentifier()}
            for t in sorted(top):
                args += ['--collect-submodules', t]
    import transformers                    # it looks for its own .py files while running, so it goes in as plain files
    plain = os.path.join(work, 'transformers')
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(os.path.dirname(transformers.__file__), plain, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for m in LEAVE:
        args += ['--exclude-module', m]
    for name, window in (('LosslessQuinaryStudio', '--windowed'), ('studio-tool', '--console')):
        subprocess.run([sys.executable, '-m', 'PyInstaller', '--noconfirm', '--clean', '--log-level', 'ERROR', '--onedir', window, '--name', name, '--contents-directory', 'runtime', '--exclude-module', 'transformers',
                        '--distpath', os.path.join(work, 'out'), '--workpath', os.path.join(work, 'build-' + name), '--specpath', work, *args, os.path.join(ROOT, 'app', 'launch.py')], check=True)
    shutil.copytree(os.path.join(work, 'out', 'studio-tool'), OUT)
    shutil.copytree(os.path.join(work, 'out', 'LosslessQuinaryStudio'), OUT, dirs_exist_ok=True)
    shutil.copytree(plain, os.path.join(OUT, 'runtime', 'transformers'), dirs_exist_ok=True)
    notes = os.path.join(OUT, 'runtime', 'licenses')
    os.makedirs(notes)
    for name, d in have.items():           # every package's own license goes along
        for f in d.files or []:
            if re.search(r'licen[cs]e|notice|copying', f.name, re.I) and os.path.isfile(d.locate_file(f)):
                shutil.copy2(d.locate_file(f), os.path.join(notes, f'{name}-{f.name}'))
    for lib in ('tk', 'openssl', 'libffi', 'libsqlite', 'liblzma', 'xz', 'bzip2', 'libexpat', 'libzlib', 'zlib'):      # the C libraries that came with Python
        for d in glob.glob(os.path.join(os.environ.get('CONDA_PACKAGES', ''), lib + '-[0-9]*', 'info', 'licenses')) if os.environ.get('CONDA_PACKAGES') else []:
            for r_, _, fs in os.walk(d):
                for f in fs:
                    shutil.copy2(os.path.join(r_, f), os.path.join(notes, f'{lib}-{f}'))
    for f in ('LICENSE.txt', 'LICENSE_PYTHON.txt', 'LICENSE'):
        if os.path.exists(os.path.join(sys.base_prefix, f)):
            shutil.copy2(os.path.join(sys.base_prefix, f), os.path.join(notes, 'python-LICENSE.txt'))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs)
    print(f'{OUT}: {size / 1e6:.0f} MB, {len(have)} packages:', ' '.join(f'{n}={d.version}' for n, d in have.items()))


main()
