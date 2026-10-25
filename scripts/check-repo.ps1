# Structure checks for the study repository.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$required = @(
    "README.md",
    "UPSTREAM.md",
    "PROGRESS.md",
    "notes\check_notes.py",
    "notes\GLOSSARY.md",
    "interview\FORMULAS.md",
    "experiments\checks\test_core_identities.py",
    "assignments\iap2026\starter\lab_one.ipynb",
    "assignments\iap2026\starter\lab_two.ipynb",
    "assignments\iap2026\starter\lab_three.ipynb",
    "slides\iap2026\20260120_Lecture_01.pdf",
    "slides\iap2026\20260130_Lecture_05.pdf",
    "interview\CODING.md",
    "interview\SYSTEM-DESIGN.md",
    "interview\MOCK.md",
    "interview\PAPERS.md",
    "solutions\iap2026\toy-suite\README.md",
    "solutions\iap2026\toy-suite\RESULTS.md",
    "solutions\iap2026\toy-suite\artifacts\summary.json"
)

foreach ($n in 1..7) {
    if (-not (Get-ChildItem "solutions\iap2026\toy-suite\artifacts\figures\fig${n}_*.png" -ErrorAction SilentlyContinue)) {
        Write-Error "missing figure fig${n}_*.png"
    }
}

$summary = Get-Content "solutions\iap2026\toy-suite\artifacts\summary.json" -Raw | ConvertFrom-Json
if ($summary.contains_quick_runs) {
    Write-Error "summary.json was built from --quick runs"
}

foreach ($rel in $required) {
    if (-not (Test-Path $rel)) {
        Write-Error "missing $rel"
    }
}

$expected = @{
    "assignments\iap2026\starter\lab_one.ipynb" = 48604
    "assignments\iap2026\starter\lab_two.ipynb" = 110393
    "assignments\iap2026\starter\lab_three.ipynb" = 471333
}
foreach ($rel in $expected.Keys) {
    $size = (Get-Item $rel).Length
    if ($size -ne $expected[$rel]) {
        Write-Error "$rel size $size != $($expected[$rel])"
    }
}

python notes/check_notes.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "OK: repository structure"
