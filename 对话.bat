@echo off
chcp 65001 >nul
cd /d D:\JEPA
echo === JEPA-Lite 交互模式（输入文字=续写；/exit 退出）===
.venv\Scripts\python.exe -X utf8 -m jepla chat
pause
