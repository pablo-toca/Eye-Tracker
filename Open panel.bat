@echo off
cd /d "%~dp0"
py -c "import customtkinter" 2>nul || (echo Instalando customtkinter... & py -m pip install customtkinter)
start "" pyw tracker_panel.py
