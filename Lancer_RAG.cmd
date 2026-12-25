@echo off
cd /d "%~dp0"
where ollama >nul 2>nul
if errorlevel 1 (
  echo Installez Ollama : https://ollama.com/download puis relancez ce fichier.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe (
  python -m venv .venv
  if errorlevel 1 goto erreur
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto erreur
ollama pull qwen2.5:3b
if errorlevel 1 goto erreur
.venv\Scripts\python.exe rag.py
if errorlevel 1 goto erreur
.venv\Scripts\python.exe -m streamlit run app.py
if not errorlevel 1 exit /b
:erreur
echo Echec. Lisez le message ci-dessus.
pause
