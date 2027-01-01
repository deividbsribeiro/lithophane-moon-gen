$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
# A CPU runtime keeps the portable build small and works without CUDA installed.
py -3.12 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw 'Could not create the build environment.' }
& .\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
if ($LASTEXITCODE -ne 0) { throw 'Could not install build dependencies.' }
& .\build_opencv.ps1
if ($LASTEXITCODE -ne 0) { throw 'Could not build the reduced OpenCV module.' }
# PyInstaller cannot remove its own folders when Windows marks them read-only.
if (Test-Path build\windows) { Remove-Item -Recurse -Force build\windows }
& .\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean windows.spec
if ($LASTEXITCODE -ne 0) { throw 'Executable build failed.' }
