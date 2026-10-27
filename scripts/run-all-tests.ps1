# Run note checks and identity tests from the repo root.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

python notes/check_notes.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m pytest -q experiments/checks
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m pytest -q solutions/iap2026/toy-suite/tests
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m pytest -q solutions/iap2026/lab1-odes-sdes/tests
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m pytest -q solutions/iap2026/lab2-flow-score/tests
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m pytest -q solutions/iap2026/lab3-dit-vae/tests
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

python -m pytest -q solutions/cme296-labs/tests
exit $LASTEXITCODE
