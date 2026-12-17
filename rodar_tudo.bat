@echo off
rem Prepara o ambiente, baixa a base, treina, avalia, registra no MLflow e testa. Pode rodar de novo.
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONPATH=%~dp0src
if not exist .venv\Scripts\python.exe (
    echo [1/7] Criando ambiente virtual...
    py -3.12 -m venv .venv || goto erro
)
set PY=.venv\Scripts\python.exe
echo [2/7] Instalando bibliotecas...
%PY% -m pip install -q -r requirements.txt || goto erro
echo [3/7] Baixando e conferindo a base da UCI...
%PY% -m propensao.dados || goto erro
echo [4/7] Executando o notebook de exploracao...
%PY% -m nbconvert --to notebook --execute --inplace notebooks\01_exploracao.ipynb || goto erro
echo [5/7] Treinando, avaliando e registrando no MLflow (alguns minutos)...
%PY% -m propensao.pipeline || goto erro
echo [6/7] Pontuando o arquivo de exemplo...
%PY% -m propensao.predicao exemplos\clientes_novos.csv exemplos\clientes_pontuados.csv || goto erro
echo [7/7] Rodando os testes...
%PY% -m pytest -q || goto erro
echo.
echo PRONTO. Use abrir_app.bat para o app e abrir_mlflow.bat para as execucoes.
pause
exit /b 0
:erro
echo.
echo Algo falhou. A mensagem esta logo acima. Corrija ou rode este arquivo de novo.
pause
exit /b 1
