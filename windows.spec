# Reproducible one-file CPU build. Keep only inference and supported image formats.
from pathlib import Path
from PyInstaller.utils.hooks import collect_dynamic_libs

# build_opencv.ps1 creates this reduced module. It replaces the full PyPI package.
OPENCV = Path(SPECPATH) / 'build' / 'opencv' / 'cv2.pyd'
if not OPENCV.is_file():
    raise SystemExit('Run build_opencv.ps1 first: build/opencv/cv2.pyd is missing.')

a = Analysis(
    ['lithophane_moon_generator.py'],
    binaries=collect_dynamic_libs('onnxruntime') + [(str(OPENCV), '.')],
    datas=[('resources/moon.ico', 'resources')],
    hiddenimports=['onnxruntime'],
    excludes=['cv2',
              'onnxruntime.tools', 'onnxruntime.transformers', 'onnxruntime.quantization',
              'PIL.AvifImagePlugin', 'PIL._avif'],
)
# Python inference uses the self-contained pybind11 extension, not the separate
# ONNX C API DLL. Keep the provider DLLs used by the Python extension.
a.binaries = [entry for entry in a.binaries
              if entry[0].replace('\\', '/').split('/')[-1] != 'onnxruntime.dll']
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name='LithophaneMoonGenerator', console=False, icon='resources/moon.ico',
    upx=False,
)
