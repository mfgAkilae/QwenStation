# Builds Qwen-Station-q27.exe (one file, no console window, native q27 bundled) with PyInstaller.
#   .\build-exe.ps1                 build into .\dist
#   .\build-exe.ps1 -Release        build, then write dist\Qwen-Station-Setup-<version>.exe with a SHA256 file
#   .\build-exe.ps1 -SkipTests      skip the unit tests before building
param(
    [switch]$Release,
    [switch]$SkipTests,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$Q27Url = 'https://github.com/mkyt/qwen3-27b-5090/releases/download/v0.8.1/qwen3-27b-5090-v0.8.1-windows-x64.zip'
$Q27Sha256 = '86da65cd3d880735efaa99567fe7902a40d3d41a68e860c0f0dd2e07ed9c0dbe'

$build = Join-Path $PSScriptRoot '.build'
$venvPython = Join-Path $build 'venv\Scripts\python.exe'
if (-not (Test-Path $venvPython)) {
    & $Python -m venv (Join-Path $build 'venv')
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the build venv.' }
}
& $venvPython -m pip install --quiet --disable-pip-version-check 'pyinstaller>=6.10,<7'
if ($LASTEXITCODE -ne 0) { throw 'Could not install PyInstaller.' }

if (-not $SkipTests) {
    & $venvPython -m unittest discover -s tests
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed; no exe built.' }
}

$icon = Join-Path $build 'qwen-station.ico'
& $venvPython make_icon.py $icon
if ($LASTEXITCODE -ne 0) { throw 'Could not render the icon.' }

# Download or verify the pinned native Windows q27 runtime archive.
$downloads = Join-Path $build 'downloads'
New-Item -ItemType Directory -Path $downloads -Force | Out-Null
$q27Zip = Join-Path $downloads 'q27-windows-x64.zip'
if (-not (Test-Path $q27Zip)) {
    Write-Host "Downloading $Q27Url ..."
    $part = "$q27Zip.part"
    Invoke-WebRequest -Uri $Q27Url -OutFile $part -UseBasicParsing
    Move-Item -Path $part -Destination $q27Zip -Force
}
$actualHash = (Get-FileHash $q27Zip -Algorithm SHA256).Hash.ToLower()
if ($actualHash -ne $Q27Sha256) {
    throw "q27-windows-x64.zip SHA256 mismatch: expected $Q27Sha256, got $actualHash"
}

& $venvPython packaging/bundle-runtimes.py windows
if ($LASTEXITCODE -ne 0) { throw 'Could not bundle the Qwen4 runtimes.' }
$bundles = Join-Path $build 'bundles\windows'

$engine = Join-Path $build 'engine'
if (Test-Path $engine) { Remove-Item $engine -Recurse -Force }
Copy-Item (Join-Path $PSScriptRoot 'qwen_station\engine') $engine -Recurse
Get-ChildItem $engine -Recurse -File -Include *.py, *.env | ForEach-Object {
    $text = [IO.File]::ReadAllText($_.FullName)
    [IO.File]::WriteAllText($_.FullName, $text.Replace("`r`n", "`n"), [Text.UTF8Encoding]::new($false))
}
Get-ChildItem $engine -Recurse -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force
Copy-Item $q27Zip (Join-Path $engine 'q27-windows-x64.zip') -Force

& $venvPython -m PyInstaller --noconfirm --clean --onefile --windowed `
    --name 'Qwen-Station-q27' --icon $icon `
    --add-data "$(Join-Path $PSScriptRoot 'qwen_station\dashboard.html');qwen_station" `
    --add-data "$bundles\llama-*.zip;qwen_station\bundles" `
    --add-data "$bundles\cudart-*.zip;qwen_station\bundles" `
    --add-data "$engine;qwen_station\engine" `
    --add-data "$(Join-Path $PSScriptRoot 'qwen_station\setup-qwen-lan.ps1');qwen_station" `
    --distpath (Join-Path $PSScriptRoot 'dist') `
    --workpath (Join-Path $build 'work') --specpath $build `
    run-station.py
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }

$exe = Join-Path $PSScriptRoot 'dist\Qwen-Station-q27.exe'
Write-Host "Built: $exe ($([math]::Round((Get-Item $exe).Length / 1MB, 1)) MB)"
if ($Release) {
    $version = (& $venvPython -c "import qwen_station; print(qwen_station.__version__)").Trim()
    if ($LASTEXITCODE -ne 0 -or -not $version) { throw 'Could not read the version.' }
    $setup = Join-Path $PSScriptRoot "dist\Qwen-Station-Setup-$version.exe"
    Copy-Item $exe $setup -Force
    $hash = (Get-FileHash $setup -Algorithm SHA256).Hash.ToLower()
    Set-Content -Path "$setup.sha256" -Value "$hash  $(Split-Path $setup -Leaf)" -Encoding ascii
    Write-Host "Release: $setup ($([math]::Round((Get-Item $setup).Length / 1MB, 1)) MB)"
    Write-Host "SHA256:  $hash"
}
