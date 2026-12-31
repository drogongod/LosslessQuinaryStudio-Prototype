# Older tools

These are the earlier LosslessQuinaryStudio programs, kept because they work and because the experiments matter. **For exact models, use the main program one folder up instead.**

What is here: a converter for base 3 and base 5 with a slider from exact to heavily rounded, and experiments with a chat memory, growing a model by adding parameters, and learning on the spot.

Known limits:
- Its lossless `.lqs` copies are exact on disk but are unpacked to 32-bit floats when they run, so they need *more* memory than the original.
- The rounded settings (`.lqp`) run packed, but they lose quality on models that were not trained for so few digits.
- Its files and the main program's `.egypt5` files are different formats.

Start it with `Run_Studio.bat`; build its engine first with `build_native_dlls.bat`. More in [HELP.md](HELP.md). Test: `python tests/test_studio_prototype.py`.
