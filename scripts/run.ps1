param(
    [string]$ImagePath = "",
    [int]$Levels = 22,
    [double]$SymShare = 0.30,
    [double]$DiversityBoost = 0.40
)

$ErrorActionPreference = "Continue"
$RepoRoot = Split-Path $PSScriptRoot -Parent

if (-not $ImagePath) {
    $ImagePath = Read-Host "Enter path to any image (portrait, object, or scene)"
}
$ImagePath = $ImagePath.Trim().Trim('"')

if (-not (Test-Path -LiteralPath $ImagePath)) {
    Write-Host "ERROR: File not found: $ImagePath" -ForegroundColor Red
    exit 1
}

$env:PYTHONPATH = Join-Path $RepoRoot "src"
$env:PYTHONUTF8 = "1"
$OutDir = Join-Path $RepoRoot "output"

python -m polyglyph $ImagePath `
    --levels $Levels `
    --min-cols 12 `
    --max-cols 240 `
    --sym-share $SymShare `
    --diversity-boost $DiversityBoost `
    --open-web `
    --out $OutDir