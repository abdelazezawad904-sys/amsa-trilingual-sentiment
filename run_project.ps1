$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvRoot = Join-Path $ProjectRoot ".venv"
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Requirements = Join-Path $ProjectRoot "requirements.txt"
$Stamp = Join-Path $ProjectRoot ".venv\.requirements.stamp"
$Logs = Join-Path $ProjectRoot "logs"
$StreamlitUrl = "http://localhost:8501"
$FastApiUrl = "http://127.0.0.1:8000/docs"
$HuggingFaceUrl = "https://huggingface.co/osamanaguib/trilingual-sentiment-lora"

function Test-ProjectPython {
    if (-not (Test-Path $Python)) {
        return $false
    }

    try {
        & $Python --version *> $null
        return ($LASTEXITCODE -eq 0)
    }
    catch {
        return $false
    }
}

Set-Location $ProjectRoot

if (-not (Test-Path $Logs)) {
    New-Item -ItemType Directory -Path $Logs | Out-Null
}

if (-not (Test-ProjectPython)) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
            Write-Host "Could not find Python or uv. Install Python 3.10+ or uv, then run again." -ForegroundColor Red
            exit 1
        }
        Write-Host "Creating virtual environment with python -m venv..." -ForegroundColor Cyan
        python -m venv $VenvRoot
    }
    else {
        if (Test-Path $VenvRoot) {
            $BackupVenv = Join-Path $ProjectRoot (".venv_broken_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
            Move-Item -LiteralPath $VenvRoot -Destination $BackupVenv
            Write-Host "Moved broken virtual environment to: $BackupVenv" -ForegroundColor Yellow
        }

        Write-Host "Creating virtual environment..." -ForegroundColor Cyan
        uv venv $VenvRoot --python 3.11
    }
}

if (-not (Test-ProjectPython)) {
    Write-Host "Virtual environment was created, but Python still cannot run at: $Python" -ForegroundColor Red
    exit 1
}

$NeedsInstall = -not (Test-Path $Stamp)
if ((Test-Path $Stamp) -and (Test-Path $Requirements)) {
    $NeedsInstall = (Get-Item $Requirements).LastWriteTimeUtc -gt (Get-Item $Stamp).LastWriteTimeUtc
}

if ($NeedsInstall) {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        & $Python -m pip install -r $Requirements
    }
    else {
        uv pip install --python $Python -r $Requirements
    }
    Set-Content -Path $Stamp -Value (Get-Date -Format o)
}

# Use bundled local Hugging Face cache offline if present; otherwise allow download on first run.
$LocalHuggingFace = Join-Path $ProjectRoot "huggingface"
if (Test-Path $LocalHuggingFace) {
    $env:HF_HOME = $LocalHuggingFace
    $env:HF_HUB_CACHE = Join-Path $LocalHuggingFace "hub"
    $env:TRANSFORMERS_CACHE = Join-Path $LocalHuggingFace "hub"
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:HF_HUB_OFFLINE = "1"
    $env:AMSA_ALLOW_MODEL_DOWNLOAD = "0"
}
else {
    $env:AMSA_ALLOW_MODEL_DOWNLOAD = "1"
}

function Stop-PortProcess {
    param([int]$Port)

    $connections = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue
    $processIds = $connections | Select-Object -ExpandProperty OwningProcess -Unique

    foreach ($processId in $processIds) {
        if ($processId -and $processId -ne $PID) {
            Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host "Starting Trilingual Sentiment project..." -ForegroundColor Cyan

Stop-PortProcess -Port 8000
Stop-PortProcess -Port 8501

$ApiLog = Join-Path $Logs "api.log"
$StreamlitLog = Join-Path $Logs "streamlit.log"

Start-Process powershell -ArgumentList @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-Command",
    "cd `"$ProjectRoot`"; & `"$Python`" -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000 *> `"$ApiLog`""
) -WindowStyle Hidden

Start-Process powershell -ArgumentList @(
    "-NoProfile",
    "-ExecutionPolicy", "Bypass",
    "-Command",
    "cd `"$ProjectRoot`"; & `"$Python`" -m streamlit run main.py --server.port 8501 --server.headless true --server.fileWatcherType none *> `"$StreamlitLog`""
) -WindowStyle Hidden

Start-Sleep -Seconds 3

Start-Process $StreamlitUrl
Start-Process $FastApiUrl
Start-Process $HuggingFaceUrl

Write-Host "Streamlit app:    $StreamlitUrl" -ForegroundColor Green
Write-Host "FastAPI Swagger: $FastApiUrl" -ForegroundColor Green
Write-Host "Hugging Face:    $HuggingFaceUrl" -ForegroundColor Green
Write-Host "Logs:             $Logs" -ForegroundColor DarkGray
