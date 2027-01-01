# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""What is inside the two .exe files. They bring Python along and run the readable source that lies next to them:
LosslessQuinaryStudio.exe opens studio.py; studio-tool.exe runs the script it is given, like python.exe would."""
import os, runpy, sys
here = os.path.dirname(os.path.abspath(sys.executable))
words = [w for w in sys.argv[1:] if w != '-u']
if os.path.basename(sys.executable).lower().startswith('studio-tool'):
    if not words:
        raise SystemExit('Usage: studio-tool.exe SCRIPT.py [its words]   for example: studio-tool.exe egypt\\egypt_model.py')
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(line_buffering=True)
    script = os.path.abspath(words[0])
    sys.argv = [script, *words[1:]]
else:
    script = os.path.join(here, 'studio.py')
    sys.argv = [script]
sys.path.insert(0, os.path.dirname(script))
runpy.run_path(script, run_name='__main__')
