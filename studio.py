# Copyright (c) Jonathan David Wint. PolyForm Noncommercial 1.0.0; commercial use needs a paid license (see LICENSE).
"""LosslessQuinaryStudio: the window. Convert a model (lossless, or lossy and small), then chat with it on the processor or an NVIDIA card.

The heavy work runs in separate programs (egypt/egypt_model.py and egypt/egypt_chat.py), so the window never freezes
and a problem there can not take the window down."""
import json
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from tkinter import filedialog, ttk

ROOT = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(ROOT, 'egypt')
EXT = '.dll' if os.name == 'nt' else '.so'
QUIET = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
VERSION = '1.2.0'
FROZEN = getattr(sys, 'frozen', False)     # started from LosslessQuinaryStudio.exe, which brings its own Python
HOME = 'https://github.com/drogongod/LosslessQuinaryStudio-Prototype'
ABOUT = f'''LosslessQuinaryStudio {VERSION}
Copyright (c) Jonathan David Wint

What it does
Makes a smaller copy of a language model and runs it straight from that copy, on an ordinary processor or on an NVIDIA graphics card, with no multiplication. You choose how small:
   Lossless: every bit of the original is kept, in base 5. The free lunch.
   Small: LOSSY. Two ternary digits for each weight, about a fifth of the size. Fast, and still close to the original.
   Tiny: LOSSY. One base-5 digit for each weight. The smallest and fastest, and it makes more mistakes. Do not trust it with exact lists or arithmetic.

Sleep
After the rounding, a Small or Tiny model can sleep: layer by layer it practises giving the original's answers, and then its last layers practise together. The file stays exactly as big. Tiny sleeps unless you turn it off; for Small it is a choice. It needs an NVIDIA card. Lossless never sleeps: it is an exact copy and stays one.

What it is not
The .egypt5 files it makes are a new format. They do NOT open in llama.cpp, Ollama, LM Studio, vLLM or Transformers. Only this program runs them today. The format is described in FORMAT.md.

Lossless is also not quantization: it keeps every bit. Small and Tiny ARE quantization, and we say so: most of each weight is rounded away. The measured differences are in TEST_RESULTS.md.

License
Free for personal, study, research and other noncommercial use (PolyForm Noncommercial 1.0.0).
Using it to make money needs a paid license from the author: see COMMERCIAL.md.
Models keep their own licenses.
'''


KINDS = (   # command, name, what it means
    ('convert', 'Lossless', 'the free lunch: every weight kept exactly, about 57 to 68% of the size'),
    ('small', 'Small', 'lossy: about a fifth of the size, much faster, close to the original'),
    ('tiny', 'Tiny', 'lossy: the smallest and fastest, makes more mistakes'))


def python(lossy=False):
    """The program that runs the scripts. Making Small and Tiny needs PyTorch, which the .exe does not bring: Install.bat and Add Small and Tiny.bat put it in .venv."""
    if not FROZEN:
        return sys.executable
    own = os.path.join(ROOT, '.venv', 'Scripts', 'python.exe')
    return own if lossy and os.path.exists(own) else os.path.join(ROOT, 'studio-tool.exe')


def built(name):
    return os.path.exists(os.path.join(ENGINE, name + EXT))


class Studio:
    def __init__(self, root):
        self.root = root
        self.messages = queue.Queue()      # (kind, program, line) from the worker programs
        self.job = None                    # running conversion
        self.chat = None                   # running chat program
        self.source, self.target, self.model = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.kind = tk.StringVar(value='convert')
        self.sleep = tk.BooleanVar(value=False)
        self.where = tk.StringVar(value='--card' if built('egypt_card') else '--cpu')
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)
        pages = [ttk.Frame(self.tabs, padding=10) for _ in range(3)]
        for page, name in zip(pages, ('  1. Convert  ', '  2. Chat  ', '  About and license  ')):
            self.tabs.add(page, text=name)
        self._build_convert(pages[0])
        self._build_chat(pages[1])
        self._build_about(pages[2])
        root.bind('<Destroy>', lambda e: e.widget is root and self.shut_down())
        self._tick()

    # ---------- layout ----------
    def _text(self, parent, height=10):
        frame = ttk.Frame(parent)
        box = tk.Text(frame, height=height, wrap=tk.WORD, state=tk.DISABLED, font=('Segoe UI', 10), padx=8, pady=6)
        bar = ttk.Scrollbar(frame, command=box.yview)
        box.config(yscrollcommand=bar.set)
        bar.pack(side=tk.RIGHT, fill=tk.Y)
        box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        return frame, box

    def _folder_row(self, parent, row, label, variable):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, padx=(0, 8))
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky=tk.EW, pady=3)
        ttk.Button(parent, text='Browse...', command=lambda: self._pick(variable)).grid(row=row, column=2, padx=(6, 0))

    def _build_convert(self, page):
        page.columnconfigure(1, weight=1)
        page.rowconfigure(6, weight=1)
        ttk.Label(page, text='Make a smaller copy of a model. The original is only read, never changed.').grid(row=0, column=0, columnspan=3, sticky=tk.W, pady=(0, 8))
        self._folder_row(page, 1, 'Original model folder', self.source)
        self._folder_row(page, 2, 'New empty folder', self.target)
        ttk.Label(page, foreground='#555', text='Works with Qwen3 and Gemma 4 models in .safetensors format, stored as BF16 (the usual download). Not GGUF. '
                  'Small and Tiny also need PyTorch (run "Add Small and Tiny.bat" once) and, for large models, an NVIDIA card.', wraplength=820).grid(row=4, column=0, columnspan=3, sticky=tk.W, pady=6)
        kinds = ttk.Frame(page)
        kinds.columnconfigure(1, weight=1)
        kinds.grid(row=3, column=0, columnspan=3, sticky=tk.W, pady=(6, 0))
        for i, (value, name, meaning) in enumerate(KINDS):
            ttk.Radiobutton(kinds, text=name, variable=self.kind, value=value, command=self._kind_changed).grid(row=i, column=0, sticky=tk.W, padx=(0, 10))
            ttk.Label(kinds, text=meaning, foreground='#555').grid(row=i, column=1, sticky=tk.W)
        nap = ttk.Frame(kinds)             # on its own, so its long line does not push the descriptions aside
        nap.grid(row=len(KINDS), column=0, columnspan=2, sticky=tk.W, pady=(4, 0))
        self.sleep_box = ttk.Checkbutton(nap, variable=self.sleep, state=tk.DISABLED, text='Let it sleep')
        self.sleep_box.pack(side=tk.LEFT)
        ttk.Label(nap, text='it practises being the original: same size, closer to the original.\nNeeds an NVIDIA card. About 20 minutes more for a 12B model on a fast card', foreground='#555').pack(side=tk.LEFT, padx=(8, 0))
        row = ttk.Frame(page)
        row.grid(row=5, column=0, columnspan=3, sticky=tk.EW, pady=(0, 8))
        self.go = ttk.Button(row, text='Convert and check every weight', command=self.convert)
        self.go.pack(side=tk.LEFT)
        self.cancel = ttk.Button(row, text='Cancel', command=self.stop_convert, state=tk.DISABLED)
        self.cancel.pack(side=tk.LEFT, padx=6)
        self.progress = ttk.Progressbar(row, maximum=100)
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 0))
        self.left = ttk.Label(row, foreground='#555')
        self.left.pack(side=tk.LEFT, padx=(6, 0))
        frame, self.convert_log = self._text(page)
        frame.grid(row=6, column=0, columnspan=3, sticky=tk.NSEW)

    def _build_chat(self, page):
        page.columnconfigure(1, weight=1)
        page.rowconfigure(2, weight=1)
        self._folder_row(page, 0, 'Converted model folder', self.model)
        row = ttk.Frame(page)
        row.grid(row=1, column=0, columnspan=3, sticky=tk.EW, pady=6)
        ttk.Label(row, text='Run it on').pack(side=tk.LEFT, padx=(0, 8))
        for name, value in (('Graphics card (NVIDIA)', '--card'), ('Processor', '--cpu')):
            ttk.Radiobutton(row, text=name, variable=self.where, value=value, command=self._switched).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(row, text='Same answers from both; the card is faster.', foreground='#555').pack(side=tk.LEFT)
        self.load = ttk.Button(row, text='Load', command=self.toggle)
        self.load.pack(side=tk.RIGHT)
        frame, self.talk = self._text(page)
        frame.grid(row=2, column=0, columnspan=3, sticky=tk.NSEW)
        row = ttk.Frame(page)
        row.grid(row=3, column=0, columnspan=3, sticky=tk.EW, pady=(8, 0))
        self.say = ttk.Entry(row, font=('Segoe UI', 10))
        self.say.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.say.bind('<Return>', lambda e: self.send())
        self.send_button = ttk.Button(row, text='Send', command=self.send, state=tk.DISABLED)
        self.send_button.pack(side=tk.LEFT, padx=(6, 0))

    def _build_about(self, page):
        frame, box = self._text(page)
        frame.pack(fill=tk.BOTH, expand=True)
        self.put(box, ABOUT)
        box.see('1.0')
        ttk.Button(page, text='Open the project page', command=lambda: webbrowser.open(HOME)).pack(anchor=tk.W, pady=(8, 0))

    # ---------- helpers ----------
    @staticmethod
    def put(box, text):
        box.config(state=tk.NORMAL)
        box.insert(tk.END, text)
        box.see(tk.END)
        box.config(state=tk.DISABLED)

    def _pick(self, variable):
        folder = filedialog.askdirectory()
        if folder:
            variable.set(folder)

    def _engine_ready(self, box):
        if built('egypt_engine'):
            return True
        self.put(box, f'The engine is missing. Download the ready-to-run zip from {HOME}/releases, or build it yourself: see README.md.\n')
        return False

    def _start(self, kind, *args, talk=False, lossy=False):
        """Run one of the engine programs and pass its lines to the window."""
        program = subprocess.Popen([python(lossy), '-u', *args], stdin=subprocess.PIPE if talk else subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace',
                                   env=dict(os.environ, PYTHONIOENCODING='utf-8'), creationflags=QUIET)
        errors = []
        listen = threading.Thread(target=lambda: errors.extend(program.stderr), daemon=True)
        listen.start()

        def read():
            for line in program.stdout:
                self.messages.put((kind, program, line.rstrip('\n')))
            program.wait()
            listen.join()
            why = ''.join(errors[-3:]).strip() or 'it closed unexpectedly'
            self.messages.put((kind + ' ended', program, why if program.returncode else ''))
        threading.Thread(target=read, daemon=True).start()
        return program

    # ---------- converting ----------
    def _kind_changed(self):
        """Tiny sleeps unless told not to, Small only when asked, and Lossless never: it stays an exact copy."""
        self.sleep.set(self.kind.get() == 'tiny')
        self.sleep_box.config(state=tk.DISABLED if self.kind.get() == 'convert' else tk.NORMAL)
        self.go.config(text='Convert and check every weight' if self.kind.get() == 'convert' else 'Make the lossy copy')

    def convert(self):
        if self.job or not self._engine_ready(self.convert_log):
            return
        source, target = self.source.get().strip(), self.target.get().strip()
        if not source or not target:
            self.put(self.convert_log, 'Choose both folders first.\n')
            return
        self.go.config(state=tk.DISABLED)
        self.cancel.config(state=tk.NORMAL)
        self.progress['value'] = 0
        self.job_target = target
        self.job_half = os.path.join(target, 'model.egypt5.part')
        self.job_cancelled = False
        sleep = [] if self.kind.get() == 'convert' else ['--sleep' if self.sleep.get() else '--no-sleep']
        self.job = self._start('convert', os.path.join(ENGINE, 'egypt_model.py'), self.kind.get(), source, target, *sleep, lossy=bool(sleep))

    def stop_convert(self):
        if self.job:
            self.job_cancelled = True
            self.job.kill()

    def _converted(self, why):
        if self.job_cancelled:
            try:
                os.remove(self.job_half)
            except OSError:
                pass
            self.put(self.convert_log, 'Cancelled. The unfinished file was removed; the original was not touched.\n')
        elif why:
            self.put(self.convert_log, 'Stopped: ' + why + '\n')
        else:
            self.progress['value'] = 100
            self.model.set(self.job_target)
            self.put(self.convert_log, 'Ready to use: open the Chat tab and press Load.\n')
        if why or self.job_cancelled:
            self.progress['value'] = 0
        self.left.config(text='')
        self.job = None
        self.go.config(state=tk.NORMAL)
        self.cancel.config(state=tk.DISABLED)

    def _convert_line(self, line):
        part = re.match(r'\s*(\d+) of (\d+) parts(?:, (.*))?$', line)
        if part:
            self.progress['value'] = 90 * int(part[1]) / int(part[2])
            self.left.config(text=part[3] or '')
        else:
            night = re.match(r'\s*night (\d+) of (\d+)', line)
            if line.startswith('The healing sleep'):
                self.left.config(text='the healing sleep')
            elif night:
                self.progress['value'] = 90 + 5 * int(night[1]) / int(night[2])
            elif line.startswith('Checking'):
                self.progress['value'] = 96
                self.left.config(text='')
            self.put(self.convert_log, line + '\n')

    # ---------- chatting ----------
    def _switched(self):
        if self.chat:
            self.put(self.talk, 'Close the model and load it again to switch.\n')

    def toggle(self):
        if self.chat:
            self.stop_chat()
            self.put(self.talk, '\nModel closed.\n')
            return
        if not self._engine_ready(self.talk):
            return
        folder = self.model.get().strip()
        if not os.path.exists(os.path.join(folder, 'model.egypt5')):
            self.put(self.talk, 'That folder has no model.egypt5 file. Convert a model first, or choose the folder of one you downloaded.\n')
            return
        if self.where.get() == '--card' and not built('egypt_card'):
            self.put(self.talk, 'The graphics card engine is not here. Choose Processor, or see README.md to build it.\n')
            return
        self.put(self.talk, 'Loading...\n')
        self.load.config(text='Close')
        self.chat = self._start('chat', os.path.join(ENGINE, 'egypt_chat.py'), folder, '--pipe', self.where.get(), talk=True)

    def stop_chat(self):
        if self.chat:
            self.chat.kill()
        self.chat = None
        try:
            self.load.config(text='Load')
            self.send_button.config(state=tk.DISABLED)
        except tk.TclError:                # the window is already closing
            pass

    def send(self):
        text = self.say.get().strip()
        if not text or not self.chat or str(self.send_button['state']) == 'disabled':
            return
        self.say.delete(0, tk.END)
        self.send_button.config(state=tk.DISABLED)
        self.put(self.talk, f'\nYou: {text}\nModel: ')
        try:
            self.chat.stdin.write(json.dumps({'say': text}) + '\n')
            self.chat.stdin.flush()
        except OSError:                    # it has just closed; its last message explains why
            pass

    def _chat_line(self, line):
        try:
            message = json.loads(line)
        except ValueError:                 # not ours: some library printed a line
            return
        for kind, text in message.items():
            if kind == 'text':
                self.put(self.talk, text)
            elif kind == 'note':
                self.put(self.talk, text + '\n')
            else:                          # ready, or done with an answer
                self.put(self.talk, text + '\n' if kind == 'ready' else f'\n({text})\n' if text else '\n')
                self.send_button.config(state=tk.NORMAL)

    # ---------- the window's heartbeat ----------
    def _tick(self):
        try:
            while True:
                kind, program, line = self.messages.get_nowait()
                if program is self.job:
                    self._convert_line(line) if kind == 'convert' else self._converted(line)
                elif program is self.chat:
                    if kind == 'chat':
                        self._chat_line(line)
                    else:
                        self.put(self.talk, '\nThe model closed. ' + line + '\n')
                        self.stop_chat()
        except queue.Empty:
            pass
        self.root.after(60, self._tick)

    def shut_down(self):
        self.stop_chat()
        if self.job:                       # do not leave a conversion running without a window
            self.job.kill()
            self.job.wait(10)
            try:
                os.remove(self.job_half)
            except OSError:
                pass
            self.job = None


def sharp():
    """Ask Windows for crisp text instead of a stretched picture."""
    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def size(root):
    scale = root.winfo_fpixels('1i') / 96
    root.geometry(f'{int(900 * scale)}x{int(640 * scale)}')
    root.minsize(int(720 * scale), int(480 * scale))


def main():
    sharp()
    root = tk.Tk()
    root.title(f'LosslessQuinaryStudio {VERSION}')
    size(root)
    Studio(root)
    root.mainloop()


if __name__ == '__main__':
    main()
