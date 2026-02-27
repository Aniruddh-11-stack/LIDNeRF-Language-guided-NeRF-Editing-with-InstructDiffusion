@echo off
echo ==========================================================
echo Starting LIDNeRF Language-guided NeRF Editing
echo ==========================================================
echo.

:: Activate Python Virtual Environment
if exist ".\venv\Scripts\activate.bat" (
    call .\venv\Scripts\activate.bat
) else (
    echo [ERROR] Virtual environment not found. Please ensure 'venv' exists.
    pause
    exit /b 1
)

:: Set PYTHONPATH to include required modules
set "PYTHONPATH=%PYTHONPATH%;%CD%\taming-transformers"

:: Launch the Gradio Interface
echo Launching Gradio UI...
python edit_app.py --ckpt checkpoints\v1-5-pruned-emaonly.ckpt

pause
