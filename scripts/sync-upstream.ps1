# Download lab starters for the pinned commit.
# Does not change global git config. Official solution notebooks are not fetched.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$dest = Join-Path $root "assignments\iap2026\starter"
New-Item -ItemType Directory -Force -Path $dest | Out-Null

$commit = "0a9f2e35fae086510d9d507f024abdcf4511ec74"
$expected = @{
    "lab_one.ipynb"   = 48604
    "lab_two.ipynb"   = 110393
    "lab_three.ipynb" = 471333
}

foreach ($name in $expected.Keys) {
    $url = "https://raw.githubusercontent.com/eje24/iap-diffusion-labs/$commit/labs/$name"
    $out = Join-Path $dest $name
    Write-Host "GET $name"
    curl.exe -fL --retry 3 -o $out $url
    if ($LASTEXITCODE -ne 0) {
        Write-Error "download failed for $name (exit $LASTEXITCODE). GitHub:443 timed out on 2026-10-25; a proxy that returns 407 will not help until it is authenticated."
    }
    $size = (Get-Item $out).Length
    if ($size -ne $expected[$name]) {
        Write-Error "$name size $size != $($expected[$name])"
    }
}

Write-Host "OK: starters match the pinned blob sizes"
