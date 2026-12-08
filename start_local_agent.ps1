param(
    [string]$Model = "qwen3:0.6b",
    [int]$Port = 8501
)

$ErrorActionPreference = "Stop"
$projectRoot = $PSScriptRoot
$localRoot = Join-Path $projectRoot ".local"
$portable = Join-Path $localRoot "ollama\ollama.exe"
$installed = Get-Command ollama -ErrorAction SilentlyContinue
$ollamaCli = if ($installed) { $installed.Source } else { $portable }
if (-not (Test-Path -LiteralPath $ollamaCli)) {
    throw "Install Ollama from https://ollama.com/download/windows, then run this script again."
}

New-Item -ItemType Directory -Path $localRoot -Force | Out-Null
$env:OLLAMA_HOST = "127.0.0.1:11434"
$env:KIVARO_LOCAL_MODEL = $Model
if ($ollamaCli -eq $portable) {
    $env:OLLAMA_MODELS = Join-Path $localRoot "models"
}

try {
    $models = Invoke-RestMethod "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
} catch {
    Start-Process -FilePath $ollamaCli -ArgumentList "serve" -WindowStyle Hidden -WorkingDirectory $projectRoot `
        -RedirectStandardOutput (Join-Path $localRoot "ollama-server.log") `
        -RedirectStandardError (Join-Path $localRoot "ollama-server-error.log")
    $models = $null
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        Start-Sleep -Milliseconds 250
        try {
            $models = Invoke-RestMethod "http://127.0.0.1:11434/api/tags" -TimeoutSec 1
            break
        } catch {
            continue
        }
    }
    if (-not $models) { throw "Ollama did not start. Check .local/ollama-server-error.log." }
}

if ($Model -notin @($models.models.name)) {
    & $ollamaCli pull $Model
    if ($LASTEXITCODE -ne 0) { throw "The local model download failed." }
}

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) { throw "Create the project's .venv and install its UI dependencies first." }
Set-Location -LiteralPath $projectRoot
& $python -m streamlit run app.py --server.port $Port
