# 一键重建运行环境（新机器上跑这个）
$ErrorActionPreference = "Stop"
cd $PSScriptRoot

Write-Host "== 1/3 创建虚拟环境 .venv ==" -ForegroundColor Cyan
if (-not (Test-Path ".venv")) { python -m venv .venv }

Write-Host "== 2/3 安装 PyTorch (CPU) ==" -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -m pip install --upgrade pip -q
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& .\.venv\Scripts\python.exe -m pip install numpy -q

Write-Host "== 3/3 自检 ==" -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -X utf8 -c "import torch;print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
& .\.venv\Scripts\python.exe -X utf8 -m jepla params --config configs\lite.json

Write-Host "`n完成。下一步：" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe -X utf8 -m jepla build"
Write-Host "  .\.venv\Scripts\python.exe -X utf8 -m jepla train --config configs\lite.json --steps 300"
Write-Host "  .\.venv\Scripts\python.exe -X utf8 -m jepla chat"
