# Builds a reduced OpenCV 4.14.0 Python module containing only what the app uses.
# Output: build\opencv\cv2.pyd. windows.spec requires this file.
# Requires CMake and Visual Studio 2022 Build Tools (C++ workload).
param([int]$Jobs = [Math]::Max(1, [Environment]::ProcessorCount - 3))
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

$Version = '4.14.0'
$Sha256 = 'ee8fb9b30eb60850431b4656447080e3737b56e45719c92b67f245950609f86e'
$Work = Join-Path $PSScriptRoot 'build\opencv'
$Output = Join-Path $Work 'cv2.pyd'
if (Test-Path $Output) { Write-Host "Using existing $Output"; exit 0 }
New-Item -ItemType Directory -Force $Work | Out-Null

$Archive = Join-Path $Work "opencv-$Version.tar.gz"
if (-not (Test-Path $Archive)) {
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = 'SilentlyContinue'
    Invoke-WebRequest -UseBasicParsing -OutFile $Archive `
        "https://github.com/opencv/opencv/archive/refs/tags/$Version.tar.gz"
}
if ((Get-FileHash $Archive -Algorithm SHA256).Hash -ne $Sha256) {
    throw "Unexpected OpenCV archive checksum. Delete $Archive and try again."
}
$Source = Join-Path $Work "opencv-$Version"
if (-not (Test-Path (Join-Path $Source 'CMakeLists.txt'))) {
    & "$env:SystemRoot\System32\tar.exe" -xzf $Archive -C $Work
    if ($LASTEXITCODE -ne 0) { throw 'Could not extract the OpenCV source.' }
}

$Python = (Join-Path $PSScriptRoot '.venv\Scripts\python.exe').Replace('\', '/')
$Info = & $Python -c "import sys, numpy; print(sys.base_prefix); print(numpy.get_include())"
if ($LASTEXITCODE -ne 0) { throw 'The build environment is incomplete.' }
$Base = $Info[0].Replace('\', '/')
$NumpyInclude = $Info[1].Replace('\', '/')

$Options = @(
    '-G', 'Visual Studio 17 2022', '-A', 'x64',
    '-DBUILD_SHARED_LIBS=OFF',
    '-DBUILD_LIST=core,imgproc,imgcodecs,dnn,objdetect,python3',
    '-DCPU_BASELINE=SSE3', '-DCPU_DISPATCH=AVX2',
    '-DOPENCV_SKIP_PYTHON_LOADER=ON', '-DOPENCV_PYTHON3_INSTALL_PATH=python',
    "-DPYTHON3_EXECUTABLE=$Python", "-DPYTHON3_INCLUDE_DIR=$Base/include",
    "-DPYTHON3_LIBRARY=$Base/libs/python312.lib",
    "-DPYTHON3_NUMPY_INCLUDE_DIRS=$NumpyInclude"
)
# PNG, JPEG, TIFF, WebP, BMP, and GIF stay enabled. Unused features are removed.
$Options += 'IPP', 'OPENCL', 'ITT', 'DIRECTX', 'OPENEXR', 'OPENJPEG', 'JASPER', 'AVIF',
    'WIN32UI', 'FFMPEG', 'DSHOW', 'MSMF', 'EIGEN', 'LAPACK', 'ADE', 'OBSENSOR' |
    ForEach-Object { "-DWITH_$_=OFF" }
$Options += 'TESTS', 'PERF_TESTS', 'opencv_apps', 'JAVA', 'DOCS', 'EXAMPLES', 'ITT' |
    ForEach-Object { "-DBUILD_$_=OFF" }

$Build = Join-Path $Work 'cmake'
& cmake -S $Source -B $Build @Options
if ($LASTEXITCODE -ne 0) { throw 'OpenCV configuration failed.' }
& cmake --build $Build --config Release --target opencv_python3 --parallel $Jobs -- /p:CL_MPCount=1
if ($LASTEXITCODE -ne 0) { throw 'OpenCV build failed.' }
$Module = Get-ChildItem (Join-Path $Build 'lib') -Recurse -Filter 'cv2*.pyd' | Select-Object -First 1
if (-not $Module) { throw 'The OpenCV build produced no Python module.' }
Copy-Item $Module.FullName $Output
Write-Host "Created $Output"
