param(
    [switch]$Reingest
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "Creating virtual environment..." -ForegroundColor Cyan
    python -m venv .venv
    & (Join-Path $ProjectRoot ".venv\Scripts\pip.exe") install -r requirements.txt
}

if (-not (Test-Path (Join-Path $ProjectRoot ".env"))) {
    Copy-Item (Join-Path $ProjectRoot ".env.example") (Join-Path $ProjectRoot ".env")
    Write-Host "Created .env from .env.example (edit it to add your GROQ_API_KEY / GEMINI_API_KEY)." -ForegroundColor Yellow
}

$ArchiveCsv = Join-Path $ProjectRoot "data\archive\synthetic_interview_archive.csv"
if (-not (Test-Path $ArchiveCsv)) {
    Write-Host "Generating synthetic 10-year interview archive..." -ForegroundColor Cyan
    & $Python scripts\generate_synthetic_data.py
}

$ChromaDir = Join-Path $ProjectRoot "data\chroma_db"
if ($Reingest -or -not (Test-Path $ChromaDir)) {
    Write-Host "Running ChromaDB ingestion and company analytics pipeline..." -ForegroundColor Cyan
    & $Python scripts\ingest.py
}

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$ApiProc = Start-Process -FilePath $Python `
    -ArgumentList "-m", "uvicorn", "app.api.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $ProjectRoot -PassThru

Start-Sleep -Seconds 3

try {
    Write-Host "Starting Streamlit frontend on http://127.0.0.1:8501 ..." -ForegroundColor Green
    & $Python -m streamlit run frontend\streamlit_app.py --server.port 8501
} finally {
    if ($ApiProc -and -not $ApiProc.HasExited) {
        Write-Host "Stopping FastAPI backend (PID $($ApiProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $ApiProc.Id -Force
    }
}
