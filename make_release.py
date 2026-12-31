# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""Packs dist/LosslessQuinaryStudio-VERSION-windows.zip: the committed files that a user needs, plus the ready-built engines."""
import hashlib, os, re, subprocess, zipfile
os.chdir(os.path.dirname(os.path.abspath(__file__)))
version = re.search(r"^VERSION = '(.+)'", open('studio.py', encoding='utf-8').read(), re.M)[1]
if subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True).stdout.strip():
    raise SystemExit('commit your changes first')
name = f'LosslessQuinaryStudio-{version}-windows'
files = subprocess.run(['git', 'ls-files'], capture_output=True, text=True, check=True).stdout.split('\n')
files = [f for f in files if f and not f.startswith(('older_tools/', 'research/', '.git')) and f not in ('make_release.py', 'install.sh')]
os.makedirs('dist', exist_ok=True)
with zipfile.ZipFile(f'dist/{name}.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files + ['egypt/egypt_engine.dll', 'egypt/egypt_card.dll']:
        data = open(f, 'rb').read()
        if f.endswith(('.bat', '.txt', '.md')):          # Windows batch files need Windows line ends
            data = data.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        if re.search(rb'[Uu]sers[\\/]', data) and f.endswith('.dll'):
            raise SystemExit(f'{f} contains a folder name of this computer')
        z.writestr(f'{name}/{f}', data, zipfile.ZIP_DEFLATED)
print(name, os.path.getsize(f'dist/{name}.zip'), 'bytes, SHA-256', hashlib.sha256(open(f'dist/{name}.zip', 'rb').read()).hexdigest())
