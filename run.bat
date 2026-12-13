@echo off
rem Start the web UI and open it in the browser. Extra arguments are passed on, e.g.  run.bat --port 9000
cd /d "%~dp0"
python -m harness serve --open %*
