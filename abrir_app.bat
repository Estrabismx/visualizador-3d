@echo off
rem Abre el Visualizador 3D. La primera vez crea el entorno e instala las dependencias.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Primera ejecucion: creando el entorno virtual e instalando dependencias...
    python -m venv .venv || goto :error
    ".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :error
)

rem Instala las dependencias si requirements.txt cambio desde la ultima vez.
fc /b requirements.txt ".venv\requirements.instalado.txt" >nul 2>&1
if errorlevel 1 (
    echo Instalando dependencias...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error
    copy /y requirements.txt ".venv\requirements.instalado.txt" >nul
)

".venv\Scripts\python.exe" -m visualizador3d || goto :error
exit /b 0

:error
echo.
echo Ocurrio un error al abrir la aplicacion. Revisa el mensaje de arriba.
pause
exit /b 1
