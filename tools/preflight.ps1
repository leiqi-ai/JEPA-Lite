# 发布前自检：不联网、不改文件，只做检查并打印下一步命令
# 用法：pwsh -File tools\preflight.ps1
param([string]$Root = "D:\JEPA")

$ErrorActionPreference = "Stop"
Set-Location $Root
$fail = 0
function Ok($m)   { Write-Host "  [OK]   $m" -ForegroundColor Green }
function Warn($m) { Write-Host "  [注意] $m" -ForegroundColor Yellow }
function Bad($m)  { Write-Host "  [失败] $m" -ForegroundColor Red; $script:fail++ }

Write-Host "`n=== 1. 工具链 ===" -ForegroundColor Cyan
if (Get-Command git -ErrorAction SilentlyContinue) {
    Ok ("git " + (git --version))
} else {
    Bad "未安装 git（winget install --id Git.Git -e --source winget），装完重开终端"
}
if (Test-Path .\.venv\Scripts\python.exe) { Ok "虚拟环境存在" } else { Bad "缺少 .venv" }
if (Test-Path .\release\jepa-lite-v1.0\model.safetensors) { Ok "发布包权重存在" } else { Bad "缺少 model.safetensors，先跑 tools\export_release.py" }

Write-Host "`n=== 2. 占位符 ===" -ForegroundColor Cyan
$ph = "<your" + "-name>"          # 拼起来写，避免本脚本自己被匹配
$hits = Get-ChildItem -Recurse -File -Include *.md,*.cff,*.toml,*.yml,*.ps1 |
        Where-Object { $_.FullName -notmatch "\\\.venv\\|\\checkpoints\\|\\release\\jepa-lite-v1\.0\.zip|preflight\.ps1" } |
        Select-String -Pattern ([regex]::Escape($ph)) -List
if ($hits) {
    Bad ("仍有占位符：" + (($hits.Path | ForEach-Object { $_.Replace("$Root\", "") }) -join ", "))
} else {
    Ok "无占位符残留"
}

Write-Host "`n=== 3. 会进 Git 的文件（按 .gitignore 估算）===" -ForegroundColor Cyan
$skip = '\\.venv\\|\\checkpoints\\|__pycache__|\.egg-info|\\\.git\\|release\\jepa-lite-v1\.0\.zip|release\\jepa-lite-v1\.0\\model\.safetensors|data\\index\.pt'
$files = Get-ChildItem -Recurse -File | Where-Object { $_.FullName -notmatch $skip }
$total = ($files | Measure-Object Length -Sum).Sum
Write-Host ("  文件数 {0}，合计 {1:N2} MB" -f $files.Count, ($total/1MB))
$big = $files | Where-Object { $_.Length -gt 10MB }
if ($big) { $big | ForEach-Object { Bad ("超过 10 MB：" + $_.FullName.Replace("$Root\","")) } } else { Ok "无 >10 MB 文件" }

Write-Host "`n=== 4. 发布包完整性 ===" -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -X utf8 tools\verify_release.py 2>&1 | ForEach-Object {
    if ($_ -match "0\.000e\+00|一致： True") { Ok $_ } elseif ($_ -match "最大逐元素差|生成一致") { Bad $_ } else { Write-Host "        $_" }
}

Write-Host "`n=== 5. 指标口径 ===" -ForegroundColor Cyan
$ref = "117.0433","0.6875","0.5147","0.2425","1.5136","4.5429"
$metricTxt = Get-Content docs\最终指标.txt -Raw
$card = Get-Content MODEL_CARD.md -Raw
$miss = $ref | Where-Object { $metricTxt -notmatch [regex]::Escape($_) }
if ($miss) { Bad "docs\最终指标.txt 缺：" + ($miss -join ", ") } else { Ok "最终指标.txt 六项齐全" }
if ($card -match "117\.04" -and $card -match "4\.54") { Ok "MODEL_CARD 已同步 117.04 / 4.54" } else { Bad "MODEL_CARD 指标未同步" }

Write-Host "`n=== 6. 敏感信息粗查 ===" -ForegroundColor Cyan
$pat = "sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|密码\s*[:=]|password\s*[:=]"
$sus = Get-ChildItem -Recurse -File -Include *.md,*.py,*.json,*.txt,*.ps1,*.yml,*.cff |
       Where-Object { $_.FullName -notmatch "\\\.venv\\|\\checkpoints\\" } |
       Select-String -Pattern $pat -List
if ($sus) { Warn ("疑似密钥/口令：" + (($sus | ForEach-Object { $_.Path.Replace("$Root\","") }) -join ", ")) } else { Ok "未发现密钥样式字符串" }

Write-Host "`n=== 结论 ===" -ForegroundColor Cyan
if ($fail -eq 0) {
    Write-Host "  可以发布。下一步：" -ForegroundColor Green
    Write-Host @"
  cd $Root
  git init
  git add .
  git status                # 确认只有源码/文档/配置，没有 .venv、*.pt、89.5MB 权重
  git commit -m "JEPA-Lite v1.0.0"
  git branch -M main
  git remote add origin https://github.com/<你的用户名>/JEPA-Lite.git
  git push -u origin main
  git tag -a v1.0.0 -m "JEPA-Lite v1.0.0"
  git push origin v1.0.0
"@
} else {
    Write-Host ("  有 {0} 项未通过，先修再发。" -f $fail) -ForegroundColor Red
}
