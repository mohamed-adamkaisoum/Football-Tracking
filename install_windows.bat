@echo off
cd /d "%~dp0"
py -3.12 --version
if errorlevel 1 goto :failed
py -3.12 -m venv .venv312
if errorlevel 1 goto :failed
.venv312\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto :failed
.venv312\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :failed
.venv312\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto :failed
.venv312\Scripts\python.exe check_environment.py
if errorlevel 1 goto :failed
pause
exit /b 0
:failed
echo Installation interrompue. Lire le message ci-dessus. Python 3.12 64 bits requis.
pause
exit /b 1
