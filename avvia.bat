@echo off
setlocal
cd /d "%~dp0"

call :trova_uv
if defined UV goto avvio
echo Manca uv, il programma che installa Python e le librerie in modo controllato.
choice /c SN /m "Lo installo ora con winget"
if errorlevel 2 goto manuale
winget install --id astral-sh.uv -e --source winget
call :trova_uv
if defined UV goto avvio
echo Se l'installazione e' riuscita, chiudi questa finestra e riapri avvia.bat.
:manuale
echo Istruzioni per installare uv: https://docs.astral.sh/uv/getting-started/installation/
pause
exit /b 1

:avvio
"%UV%" sync --locked --no-dev || goto errore
start "" http://localhost:8001
"%UV%" run --locked --no-dev python -m predittore.live
pause
exit /b

:errore
echo Preparazione non riuscita: leggi il messaggio qui sopra. Al primo avvio serve internet.
pause
exit /b 1

:trova_uv
set "UV="
where uv >nul 2>nul && set "UV=uv" && exit /b
for %%P in (
  "%USERPROFILE%\.local\bin\uv.exe"
  "%LOCALAPPDATA%\Microsoft\WinGet\Links\uv.exe"
  "%LOCALAPPDATA%\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
) do if exist "%%~P" set "UV=%%~P"
exit /b
