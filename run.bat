@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo ==============================================
echo  GUARD - one-step setup and start
echo  Copies of this folder install their own tools.
echo ==============================================
echo.

rem Portable tools live in this folder, so a new PC does not need winget.
if exist "%~dp0tools\ffmpeg\bin\ffmpeg.exe" set "PATH=%~dp0tools\ffmpeg\bin;%PATH%"
if exist "%~dp0tools\node\node.exe" set "PATH=%~dp0tools\node;%PATH%"

where ffmpeg >nul 2>&1
if errorlevel 1 (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install-ffmpeg.ps1"
  if errorlevel 1 goto fail
  if exist "%~dp0tools\ffmpeg\bin\ffmpeg.exe" set "PATH=%~dp0tools\ffmpeg\bin;%PATH%"
)
where ffmpeg >nul 2>&1 || (echo ERROR: ffmpeg could not be installed. & goto fail)

where node >nul 2>&1
if errorlevel 1 (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install-node.ps1"
  if errorlevel 1 goto fail
  if exist "%~dp0tools\node\node.exe" set "PATH=%~dp0tools\node;%PATH%"
)
where npm >nul 2>&1 || (echo ERROR: npm could not be installed. & goto fail)

set "PY=python"
if exist "%~dp0tools\python\python.exe" set "PY=%~dp0tools\python\python.exe"
where python >nul 2>&1
if errorlevel 1 if not exist "%~dp0tools\python\python.exe" (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install-python.ps1"
  if errorlevel 1 goto fail
  if exist "%~dp0tools\python\python.exe" set "PY=%~dp0tools\python\python.exe"
)
"%PY%" --version >nul 2>&1 || (echo ERROR: Python could not be installed. & goto fail)

if not exist .env (
  copy /y .env.example .env >nul
  echo Created .env from .env.example. Add API keys in .env, then run this file again.
  notepad .env
  pause
  exit /b 0
)

echo ^>^> Node packages...
call npm install
if errorlevel 1 goto fail
call npm install --prefix frontend
if errorlevel 1 goto fail

if not exist ".venv\Scripts\python.exe" (
  echo ^>^> Creating image/API virtualenv .venv ...
  if exist .venv rmdir /s /q .venv
  "%PY%" -m venv .venv
  if errorlevel 1 goto fail
)
echo ^>^> Image API Python packages. First install can take several minutes...
call ".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto fail
call ".venv\Scripts\python.exe" -m pip install -r api\requirements.txt
if errorlevel 1 goto fail

findstr /r /c:"^[ ]*AUDIO_LOCAL_MODEL=pellav3" .env >nul
if errorlevel 1 (
  echo ^>^> Speech model is Spectra-AASIST3. Skipping the separate Pellav3 environment.
) else (
  if not exist ".venv-audio\Scripts\python.exe" (
    echo ^>^> Creating audio virtualenv .venv-audio ...
    if exist .venv-audio rmdir /s /q .venv-audio
    "%PY%" -m venv .venv-audio
    if errorlevel 1 goto fail
  )
  echo ^>^> Pellav3 packages...
  call ".venv-audio\Scripts\python.exe" -m pip install --upgrade pip
  if errorlevel 1 goto fail
  call ".venv-audio\Scripts\python.exe" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
  if errorlevel 1 goto fail
  call ".venv-audio\Scripts\python.exe" -m pip install -r api\audio\requirements-local.txt
  if errorlevel 1 goto fail
)

echo ^>^> Model files...
call ".venv\Scripts\python.exe" scripts\prepare_windows.py
if errorlevel 1 goto fail

echo.
echo Open the app at http://0.0.0.0:3000
echo Analysis service listens on http://0.0.0.0:8000
echo Leave both windows open. Close them to stop.
start "GUARD API" cmd /k "cd /d %~dp0 && set PATH=%PATH% && .venv\Scripts\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000"
start "GUARD UI" cmd /k "cd /d %~dp0\frontend && set PATH=%PATH% && node node_modules\next\dist\bin\next dev -p 3000 --hostname 0.0.0.0"
timeout /t 3 >nul
start http://0.0.0.0:3000
exit /b 0

:fail
echo.
echo Setup stopped because a command failed. Read the message above.
pause
exit /b 1
