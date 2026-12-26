$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$path = Join-Path $root '.gitignore'
$rules = @(
    '# ClinicalCode AI - private local research assets',
    '/.venv/',
    '/data/',
    '/models/',
    '/artifacts/',
    '/notebooks/',
    '/.clinicalcode_backups/',
    '**/__pycache__/',
    '*.pyc',
    '*.bak',
    '*.sqlite',
    '*.sqlite3',
    '*.db',
    '*.log',
    '*.env',
    '.env.*',
    '*.zip'
)
$existing = if (Test-Path -LiteralPath $path) { Get-Content -LiteralPath $path } else { @() }
$missing = @($rules | Where-Object { $existing -notcontains $_ })
if ($missing.Count -gt 0) { Add-Content -LiteralPath $path -Value (@('') + $missing) -Encoding utf8 }
Write-Host 'Ignore rules added. They do not untrack previously committed files.'
Write-Host 'Review: git status --short; git ls-files -- data models artifacts notebooks'
