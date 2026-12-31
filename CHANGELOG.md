# Changes

## 1.0.0 (2026-12-31)
First clean release.
- The exact base-5 engine is now the product, with its own window: Convert, Chat, About.
- Ready-built Windows zip and a one-click installer. No compiler needed, and PyTorch is no longer needed.
- Long talks no longer slow down badly: at word 2,000 on the graphics card, from about 9 to about 27 word-pieces a second, with the same whole-number answers.
- Models the engine can not run are refused before converting, with the reason.
- A cancelled or failed conversion cleans up after itself, so the next try works.
- A self-test compares every computer's answers with the author's, whole number for whole number.
- The format is written down in FORMAT.md.
- The earlier base-3/base-5 tools (rounded settings, memory and growth experiments) moved to `older_tools`.
