@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ==============================================
echo  GUARD - image + audio setup and start
echo  Target PC: Ryzen 5, 16 GB RAM, RTX 4050 6 GB
echo ==============================================
echo.

where node >nul 2>&1 || (echo ERROR: Install Node.js 18+ from https://nodejs.org & pause & exit /b 1)
where npm >nul 2>&1 || (echo ERROR: npm not found & pause & exit /b 1)
where python >nul 2>&1 || (echo ERROR: Install Python 3.10-3.12 64-bit from https://python.org & pause & exit /b 1)
where ffmpeg >nul 2>&1 || echo WARNING: ffmpeg is not on PATH. Pellav3 needs it. Install from https://www.gyan.dev/ffmpeg/builds/ and reopen this window.

if not exist .env (
  copy /y .env.example .env >nul
  echo Created .env from .env.example. Add your API keys, then run this file again.
  notepad .env
  pause
  exit /b 0
)

echo ^>^> Node packages...
call npm install
if errorlevel 1 goto fail
call npm install --prefix frontend
if errorlevel 1 goto fail

if not exist .venv (
  echo ^>^> Creating image/API virtualenv .venv ...
  python -m venv .venv
  if errorlevel 1 goto fail
)
echo ^>^> Image API Python packages. First install can take several minutes...
call .venv\Scripts\python.exe -m pip install --upgrade pip
call .venv\Scripts\python.exe -m pip install -r api\requirements.txt
if errorlevel 1 goto fail

if not exist .venv-audio (
  echo ^>^> Creating audio virtualenv .venv-audio ...
  python -m venv .venv-audio
  if errorlevel 1 goto fail
)
echo ^>^> Audio packages for RTX 4050 ^(PyTorch CUDA 12.4^)...
call .venv-audio\Scripts\python.exe -m pip install --upgrade pip
call .venv-audio\Scripts\python.exe -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 goto fail
call .venv-audio\Scripts\python.exe -m pip install -r api\audio\requirements-local.txt
if errorlevel 1 goto fail

echo ^>^> Model files...
call .venv\Scripts\python.exe scripts\prepare_windows.py
if errorlevel 1 goto fail

echo.
echo Starting API http://127.0.0.1:8000 and UI http://127.0.0.1:3000
echo Close both server windows to stop.
start "GUARD API" cmd /k "cd /d %~dp0 && .venv\Scripts\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000"
start "GUARD UI" cmd /k "cd /d %~dp0\frontend && npm run dev"
timeout /t 3 >nul
start http://127.0.0.1:3000
exit /b 0

:fail
echo.
echo Setup stopped because a command failed. Read the message above.
pause
exit /b 1
