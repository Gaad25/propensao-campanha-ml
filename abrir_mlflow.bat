@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
set MLFLOW_DISABLE_TELEMETRY=true
echo Abra http://127.0.0.1:5000 no navegador. Feche esta janela para encerrar.
.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
pause
