@echo off
REM One-time setup for Windows. Creates a venv and installs dependencies.
REM Usage:  setup.bat
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -U pip
python -m pip install -r requirements.txt
echo.
echo Done. To use it:
echo   .venv\Scripts\activate.bat
echo   python -m depth3d.web
echo   python -m depth3d.cli in.mp4 out_3d.mp4
