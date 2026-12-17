#!/usr/bin/env pwsh
# 一键发布到 GitHub：建仓库 → 推送 → 打 tag → 发 Release（含 82.5 MB 权重包）
#
# 用法（在 D:\JEPA 下）：
#   pwsh -File tools\publish_github.ps1 -User leqi-ai -Token ghp_xxxxxxxx
#
# 说明：
#   · Token 需要 repo + workflow 权限；脚本不会把它写进 .git/config（用一次性 HTTP 头推送）
#   · 重复执行是安全的：仓库已存在、Release 已存在都会自动跳过
#   · 不传 -SkipRelease 时会自动上传 release\jepa-lite-v1.0.zip

param(
    [Parameter(Mandatory = $true)][string]$User,
    [Parameter(Mandatory = $true)][string]$Token,
    [string]$Repo = "JEPA-Lite",
    [string]$Root = "D:\JEPA",
    [string]$Git = "D:\JEPA\.tools\MinGit\cmd\git.exe",
    [switch]$SkipRelease
)

$ErrorActionPreference = "Stop"
Set-Location $Root
if (-not (Test-Path $Git)) { throw "找不到 git：$Git" }

$api = "https://api.github.com"
$hdr = @{ Authorization = "token $Token"; "User-Agent" = "jepla-publish"; Accept = "application/vnd.github+json" }

function Step($m) { Write-Host "`n▶ $m" -ForegroundColor Cyan }

# ---------- 0. 校验身份 ----------
Step "校验 Token"
$me = Invoke-RestMethod -Uri "$api/user" -Headers $hdr -TimeoutSec 30
Write-Host "  登录身份：$($me.login)（id $($me.id)）"
if ($me.login -ne $User) { Write-Host "  提示：Token 属于 $($me.login)，与 -User 不一致，已自动改用 $($me.login)" -ForegroundColor Yellow; $User = $me.login }

# ---------- 1. 替换占位符 ----------
Step "替换文档中的用户名占位符"
$ph = "<your" + "-name>"
$n = 0
Get-ChildItem -Recurse -File -Include *.md, *.cff, *.toml, *.yml |
    Where-Object { $_.FullName -notmatch "\\\.venv\\|\\checkpoints\\|\\\.tools\\" } |
    ForEach-Object {
        $c = Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8
        if ($c -match [regex]::Escape($ph)) {
            $c.Replace($ph, $User) | Set-Content -LiteralPath $_.FullName -Encoding UTF8 -NoNewline
            $n++
        }
    }
Write-Host "  修改 $n 个文件"

# ---------- 2. 提交（含用户名修订） ----------
Step "提交到本地仓库"
& $Git config core.quotepath false
& $Git config user.name  "雷麒"
& $Git config user.email "$($me.id)+$User@users.noreply.github.com"
& $Git add -A
$dirty = (& $Git status --porcelain).Count
if ($dirty -gt 0) { & $Git commit -q -m "docs: 填入仓库地址（$User/$Repo）"; Write-Host "  新提交 $dirty 个文件" }
else { Write-Host "  工作区干净" }
& $Git commit -q --amend --no-edit --reset-author
& $Git branch -M main
& $Git tag -d v1.0.0 2>$null | Out-Null
& $Git tag -a v1.0.0 -m "JEPA-Lite v1.0.0 首次发布"
Write-Host "  HEAD: $(& $Git log --oneline -1)"

# ---------- 3. 建仓库 ----------
Step "确保远端仓库存在"
$repoBody = @{
    name        = $Repo
    description = "14.6M 参数中文文本 JEPA：双侧面防塌缩 + 读出层 + 强化学习投料，CPU 27 分钟可复现"
    private     = $false
    has_issues  = $true
    has_projects= $false
    has_wiki    = $false
} | ConvertTo-Json
try {
    $r = Invoke-RestMethod -Method Post -Uri "$api/user/repos" -Headers $hdr -Body $repoBody -TimeoutSec 60
    Write-Host "  已创建：$($r.html_url)"
} catch {
    if ($_.Exception.Response.StatusCode.value__ -eq 422) { Write-Host "  仓库已存在，继续" -ForegroundColor Yellow }
    else { throw }
}

# ---------- 4. 推送 ----------
Step "推送代码与 tag"
$clean = "https://github.com/$User/$Repo.git"
$existing = (& $Git remote) -contains "origin"
if ($existing) { & $Git remote set-url origin $clean } else { & $Git remote add origin $clean }

$b64 = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes("x-access-token:$Token"))
& $Git -c "http.extraheader=AUTHORIZATION: Basic $b64" push -u origin main
if ($LASTEXITCODE -ne 0) { throw "推送 main 失败" }
& $Git -c "http.extraheader=AUTHORIZATION: Basic $b64" push origin v1.0.0 --force
if ($LASTEXITCODE -ne 0) { throw "推送 tag 失败" }

if ($SkipRelease) { Write-Host "`n完成（已跳过 Release）"; exit 0 }

# ---------- 5. 发 Release ----------
Step "创建 Release v1.0.0"
$notesPath = Join-Path $Root "docs\release_notes.md"
$body = if (Test-Path $notesPath) { Get-Content -LiteralPath $notesPath -Raw -Encoding UTF8 }
        else { "JEPA-Lite v1.0.0 首次发布：14.59 M 可训练参数的中文文本 JEPA，CPU 27 分钟可复现。" }
$relBody = @{ tag_name = "v1.0.0"; name = "JEPA-Lite v1.0.0 — 14.6M 参数文本 JEPA，CPU 27 分钟可复现"; body = $body; draft = $false; prerelease = $false } | ConvertTo-Json
try {
    $rel = Invoke-RestMethod -Method Post -Uri "$api/repos/$User/$Repo/releases" -Headers $hdr -Body $relBody -TimeoutSec 60
} catch {
    if ($_.Exception.Response.StatusCode.value__ -eq 422) {
        $rel = Invoke-RestMethod -Uri "$api/repos/$User/$Repo/releases/tags/v1.0.0" -Headers $hdr -TimeoutSec 30
        Write-Host "  Release 已存在，复用 id $($rel.id)" -ForegroundColor Yellow
    } else { throw }
}
Write-Host "  $($rel.html_url)"

# ---------- 6. 上传权重包 ----------
$zip = Join-Path $Root "release\jepa-lite-v1.0.zip"
if (Test-Path $zip) {
    Step ("上传权重包（{0:N1} MB，可能需要几分钟）" -f ((Get-Item $zip).Length / 1MB))
    $assets = Invoke-RestMethod -Uri "$api/repos/$User/$Repo/releases/$($rel.id)/assets" -Headers $hdr -TimeoutSec 30
    if ($assets | Where-Object { $_.name -eq "jepa-lite-v1.0.zip" }) {
        Write-Host "  附件已存在，跳过" -ForegroundColor Yellow
    } else {
        $up = Invoke-RestMethod -Method Post `
            -Uri "https://uploads.github.com/repos/$User/$Repo/releases/$($rel.id)/assets?name=jepa-lite-v1.0.zip" `
            -Headers $hdr -ContentType "application/zip" -InFile $zip -TimeoutSec 1800
        Write-Host ("  已上传：{0:N1} MB  {1}" -f ($up.size / 1MB), $up.browser_download_url)
    }
} else {
    Write-Host "  未找到 $zip，跳过附件上传（可稍后手动拖到 Release 页）" -ForegroundColor Yellow
}

Write-Host "`n✅ 发布完成" -ForegroundColor Green
Write-Host "   仓库：https://github.com/$User/$Repo"
Write-Host "   发布：$($rel.html_url)"
