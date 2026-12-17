@echo off
chcp 65001 >nul
cd /d D:\JEPA
echo === JEPA-Lite 投料（强化学习） ===
echo 用法：投料.bat [资料目录] [轮数]
set DIR=%1
if "%DIR%"=="" set DIR=D:\JEPA\data
set ROUNDS=%2
if "%ROUNDS%"=="" set ROUNDS=1
.venv\Scripts\python.exe -X utf8 -m jepla feed --paths "%DIR%" --rounds %ROUNDS% --ssl-steps 60 --rl-steps 30
pause
