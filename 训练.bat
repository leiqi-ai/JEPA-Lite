@echo off
chcp 65001 >nul
cd /d D:\JEPA
echo === JEPA-Lite 预训练 ===
echo 用法：训练.bat [配置名] [步数]   例如：训练.bat lite 400
set CFG=%1
if "%CFG%"=="" set CFG=lite
set STEPS=%2
if "%STEPS%"=="" set STEPS=400
.venv\Scripts\python.exe -X utf8 -m jepla train --config configs\%CFG%.json --steps %STEPS%
pause
