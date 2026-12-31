@echo off
setlocal
title LosslessQuinaryStudio - add Small and Tiny
cd /d "%~dp0"
echo The Lossless setting works without this. MAKING Small and Tiny copies needs PyTorch.
echo Running them does not: if you downloaded a finished model, you can skip this.
echo.
echo This downloads about 3 GB from pytorch.org into this folder only.
if not exist ".venv\Scripts\python.exe" (
    echo Please run Install.bat first.
    pause
    exit /b 1
)
pause
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cu128 || goto failed
".venv\Scripts\python.exe" -c "import torch; print('PyTorch', torch.__version__, '- NVIDIA card:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none found. Large models would take very long.')" || goto failed
echo Done. Small and Tiny now work in the Convert tab.
pause
exit /b 0
:failed
echo Something went wrong. The lines above say what.
pause
exit /b 1
