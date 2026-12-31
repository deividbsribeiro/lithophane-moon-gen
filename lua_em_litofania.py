#!/usr/bin/env python3
"""Lithophane Moon Generator. Abra este arquivo sem argumentos para iniciar o Tkinter.
Python 3.10 a 3.12.

A interface prepara o retrato, projeta-o na Lua e exporta o STL. Com uma
fotografia como argumento, a linha de comando executa apenas o tratamento.
A interface e a CLI compartilham process_portrait; prepare_moon produz os
mapas da prévia e write_shell constrói a peça a partir desses mapas.

Ao abrir, o verificador oferece a instalação das dependências ausentes.
Uso: python lua_em_litofania.py photos/foto.jpg
Prévia: python lua_em_litofania.py photos/foto.jpg --resolution 1200 --preview previa.png
Settings: --rotate 45 (anti-horário), --zoom 1.05, --shift 0 -0.02
(deslocamento do centro do enquadramento em frações do lado).
Modelo padrão ISNet (~171 MiB). BiRefNet optional (--model portrait, ~928 MiB).
--mask aceita uma máscara branca sobre preto do tamanho da foto após EXIF.
--angle define a cobertura na Lua, não a rotação da câmera.
For CUDA, use onnxruntime-gpu com as bibliotecas CUDA/cuDNN e marque a opção na interface.
Os pesos são baixados uma vez para ~/.cache/portrait. The photo stays local.
Confira a prévia, principalmente se a borda atravessar uma pessoa.
"""

import argparse
import hashlib
import importlib.util
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import NamedTuple

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
except ImportError:
    hint = (
        'O aplicativo precisa do Tkinter. No instalador do Python para Windows, '
        'selecione Modify e habilite “tcl/tk and IDLE”. No Linux, instale o '
        'the Tkinter package for your Python distribution.'
    )
    if __name__ == '__main__' and sys.platform == 'win32':
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, hint, 'Lithophane Moon Generator', 16)
    raise SystemExit(hint)

# Startup and dependencies

# Imported module names and their pip packages. Add new dependencies here.
DEPENDENCIES = {
    'numpy': 'numpy',
    'cv2': 'opencv-python-headless',
    'PIL': 'Pillow',
    'onnxruntime': (
        'onnxruntime-gpu[cuda,cudnn]==1.23.2'
        if sys.platform == 'win32' and shutil.which('nvidia-smi')
        else 'onnxruntime'
    ),
}


def install_dependencies(packages):
    command = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', *packages]
    result = subprocess.run(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        errors='replace',
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(
            result.stdout.strip()[-2500:] or f'pip exited with code {result.returncode}.'
        )


def check_dependencies():
    missing = [
        pkg for module, pkg in DEPENDENCIES.items() if importlib.util.find_spec(module) is None
    ]
    if not missing:
        return True
    question = (
        'Faltam os seguintes pacotes para a Lithophane Moon Generator:\n\n'
        + ', '.join(missing)
        + f'\n\nPython: {sys.executable}\n\nInstall them now?'
    )
    if sys.argv[1:] and sys.stdin and sys.stdin.isatty():
        if input(question + ' [s/N] ').strip().lower() not in ('s', 'sim'):
            return False
        install_dependencies(missing)
    elif sys.argv[1:]:
        print(
            question + '\nOpen the application without arguments to authorize installation.',
            file=sys.stderr,
        )
        return False
    else:
        dialog = tk.Tk()
        try:
            dialog.title('Lithophane Moon Generator')
            consent = tk.BooleanVar(dialog, False)
            prompt = ttk.Frame(dialog, padding=16)
            prompt.pack(fill='both', expand=True)
            ttk.Label(prompt, text=question, wraplength=580).pack(anchor='w')
            ttk.Button(prompt, text='Instalar', command=lambda: consent.set(True)).pack(
                side='left', pady=10
            )
            ttk.Button(prompt, text='Sair', command=lambda: consent.set(False)).pack(
                side='left', padx=6
            )
            dialog.protocol('WM_DELETE_WINDOW', lambda: consent.set(False))
            dialog.wait_variable(consent)
            if not consent.get():
                return False
            prompt.destroy()
            ttk.Label(dialog, text='Instalando ' + ', '.join(missing), padding=16).pack()
            progress = ttk.Progressbar(dialog, mode='indeterminate', length=320)
            progress.pack(padx=16, pady=(0, 16))
            progress.start()
            dialog.protocol('WM_DELETE_WINDOW', lambda: None)
            with ThreadPoolExecutor(max_workers=1) as pool:
                task = pool.submit(install_dependencies, missing)

                def poll():
                    if task.done():
                        dialog.quit()
                    else:
                        dialog.after(150, poll)

                dialog.after(0, poll)
                dialog.mainloop()
                task.result()
        except (OSError, RuntimeError) as exc:
            messagebox.showerror('Dependency installation failed', str(exc), parent=dialog)
            return False
        finally:
            dialog.destroy()
    # A new interpreter also recognizes the newly installed packages.
    raise SystemExit(
        subprocess.call([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    )


if __name__ == '__main__' and not check_dependencies():
    raise SystemExit(1)

# Dependencies are checked before the heavy imports so the installer can run on first use.
import cv2 as cv
import numpy as np
from PIL import Image, ImageOps, ImageTk, TiffImagePlugin

ProgressCallback = Callable[[int, str], None]


# Project files, atomic writes, and reference maps


IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.gif', '.tif', '.tiff')
IMAGE_PATTERNS = tuple('*' + extension for extension in IMAGE_EXTENSIONS)


def discover_input_paths(folder: Path) -> tuple[str, str, str]:
    """Suggests the photo, height map, and albedo map. Unmatched fields stay empty."""
    photos_dir = folder / 'photos'
    assets = folder / 'assets'
    # Projetos antigos também podem guardar entradas na raiz ou fotos em assets.
    files = sorted(path for path in folder.iterdir() if path.is_file())
    if assets.is_dir():
        files.extend(sorted(path for path in assets.iterdir() if path.is_file()))
    photos = [
        path for path in (*photos_dir.iterdir(), *files)
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        and not (path.parent == assets and path.suffix.lower() in ('.tif', '.tiff'))
        and not any(term in path.stem.lower() for term in ('heightmap', 'height_map', 'height map'))
    ]
    photos.sort(key=lambda p: (p.parent != photos_dir, p.name.casefold()))
    tifs = [path for path in files if path.suffix.lower() in ('.tif', '.tiff')]

    def first_map(terms):
        return next((str(p) for p in tifs if any(term in p.stem.lower() for term in terms)), '')

    photo = str(photos[0]) if photos else ''
    return photo, first_map(('ldem', 'height', 'altura', 'elev')), first_map(('lroc', 'albedo', 'color'))


def atomic_save(path, writer):
    """Publishes a file after the complete write on the same filesystem."""
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        writer(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


LUNAR_ASSETS = ('ldem_64_uint.tif', 'lroc_color_16bit_srgb_8k.tif')


def lunar_asset_complete(path: Path) -> bool:
    """Checks the TIFF directory and block bounds without decoding the entire map."""
    try:
        with path.open('rb') as file:
            length = os.fstat(file.fileno()).st_size
            header = file.read(8)
            if header[:4] in (b'II+\x00', b'MM\x00+'):
                header += file.read(8)
            tags = TiffImagePlugin.ImageFileDirectory_v2(header)
            if not 0 < tags.next < length:
                return False
            file.seek(tags.next)
            tags.load(file)
            offsets, sizes = (tags[324], tags[325]) if 324 in tags else (tags[273], tags[279])
            return (
                tags[257] > 0
                and tags[256] == 2 * tags[257]
                and len(offsets) == len(sizes) > 0
                and all(0 < size and 0 < pos <= length - size for pos, size in zip(offsets, sizes))
            )
    except (
        FileNotFoundError,
        KeyError,
        SyntaxError,
        ValueError,
        TypeError,
        IndexError,
        struct.error,
    ):
        return False


def verify_lunar_assets(folder: Path, report: ProgressCallback) -> None:
    """Replaces missing or truncated maps and publishes downloads only after validation."""
    assets = folder / 'assets'
    missing = [name for name in LUNAR_ASSETS if not lunar_asset_complete(assets / name)]
    if not missing:
        return
    references = folder / 'references.txt'
    if references.is_file():
        links = references.read_text(encoding='utf-8-sig').splitlines()
    else:
        # The script can be distributed alone because it contains the same URLs as references.txt.
        base = (
            'https://assets.science.nasa.gov/content/dam/science/cds/svs/a000000/a004700/a004720/'
        )
        links = [base + name for name in LUNAR_ASSETS]
    urls = {
        link.strip().rsplit('/', 1)[-1]: link.strip()
        for link in links
        if link.strip().startswith('https://')
    }
    for index, name in enumerate(missing):
        if name not in urls:
            raise ValueError(f'Link for {name} was not found in references.txt.')

        def download(tmp):
            report(100 * index // len(missing), f'Baixando {name}…')
            with urllib.request.urlopen(urls[name], timeout=60) as response, tmp.open('wb') as out:
                total = int(response.headers.get('Content-Length') or 0)
                received = 0
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
                    received += len(chunk)
                    fraction = min(received / total, 1) if total else 0
                    report(
                        min(99, int(100 * (index + fraction) / len(missing))),
                        f'Baixando {name} · {received // (1024 * 1024)} MiB',
                    )
                if total and received != total:
                    raise OSError(f'Download incompleto de {name}.')
            if not lunar_asset_complete(tmp):
                raise ValueError(f'The downloaded TIFF for {name} is incomplete or invalid.')

        atomic_save(assets / name, download)
    report(100, 'Lunar maps are ready.')


# Portrait processing, orientation, masking, and PNG export

CACHE = Path.home() / '.cache' / 'portrait'
BASE = 'https://github.com/danielgatis/rembg/releases/download/v0.0.0/'
MODELS = {
    'yunet': (
        'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/'
        'face_detection_yunet/face_detection_yunet_2023mar.onnx',
        '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4',
    ),
    'isnet': (
        BASE + 'isnet-general-use.onnx',
        '60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a',
    ),
    'portrait': (
        BASE + 'BiRefNet-portrait-epoch_150.onnx',
        '1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99',
    ),
}


def model(name):
    """Localiza os pesos ONNX no cache e verifica seu SHA-256 antes de usá-los."""
    url, expected = MODELS[name]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (name + '.onnx')

    def valid(p):
        digest = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest() == expected

    if not path.exists() or not valid(path):
        print('Downloading', name, '...', flush=True)
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urllib.request.urlopen(url, timeout=180) as r, tmp.open('wb') as f:
                shutil.copyfileobj(r, f, 1024 * 1024)
            if not valid(tmp):
                raise ValueError('Invalid model file: ' + name)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return str(path)


def smooth(x):
    """Transição de 0 a 1 com derivadas nulas nas extremidades da vinheta."""
    t = np.clip(x, 0, 1)
    return t * t * t * (10 + t * (6 * t - 15))


def affine(shape, angle, side):
    """Mapeia a foto para um quadrado onde a diagonal cabe em qualquer rotação."""
    h, w = shape[:2]
    scale = side / math.hypot(w, h)
    matrix = cv.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), float(angle), scale)
    matrix[:, 2] += [(side - w) / 2, (side - h) / 2]
    return matrix


def orient(rgb, fixed, threshold):
    side = 640
    detector = cv.FaceDetectorYN.create(model('yunet'), '', (side, side), 0.70)
    small = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)

    def detect(angle):
        view = cv.warpAffine(small, affine(rgb.shape, angle, side), (side, side))
        found = detector.detect(view)[1]
        if found is None:
            return np.empty((0, 15), np.float32)
        found = found[found[:, 3] >= max(16, threshold * found[:, 3].max())]
        return found

    if fixed is None:
        candidates = []
        for angle in (0, 45, -45, 90, -90, 135, -135, 180):
            f = detect(angle)
            score = ((f[:, -1] - 0.69) ** 2 * f[:, 3] ** 0.5).sum()
            candidates.append((score, angle, f))
        score, angle, faces = max(candidates, key=lambda v: v[0])
        if not len(faces):
            return 0, faces, side
        # Apenas a orientação coletiva dá uma estimativa inicial.
        eyes = np.degrees(np.arctan2(faces[:, 7] - faces[:, 5], faces[:, 6] - faces[:, 4]))
        estimate = angle + np.median(eyes)
        thumb = cv.resize(small, (0, 0), fx=800 / max(rgb.shape), fy=800 / max(rgb.shape))
        lines = cv.HoughLinesP(
            cv.Canny(thumb, 65, 150), 1, np.pi / 360, 45, minLineLength=55, maxLineGap=8
        )
        angle = angle if abs(estimate - angle) < 13 else estimate
        if lines is not None:
            x, y, u, v = lines.reshape(-1, 4).T
            delta = (np.degrees(np.arctan2(v - y, u - x)) - estimate + 45) % 90 - 45
            weights = np.hypot(v - y, u - x)
            grid = np.arange(-16, 17)
            votes = np.exp(-0.5 * ((grid[:, None] - delta) / 2) ** 2) @ weights
            if votes.max() > 200:
                angle = round(estimate + grid[votes.argmax()])
        fixed = float(angle)
    return fixed, detect(fixed), side


def segmentation_session(path, providers):
    import onnxruntime as ort

    if 'CUDAExecutionProvider' in providers and sys.platform == 'win32':
        # O cuDNN carrega seus motores adicionais durante a primeira convolução.
        # Disponibilizar os diretórios também para esse carregamento tardio.
        from importlib.metadata import PackageNotFoundError, distribution

        bins = []
        for package, directory in (('torch', 'torch/lib'), ('nvidia-cudnn-cu12', 'nvidia')):
            try:
                location = Path(distribution(package).locate_file(directory))
            except PackageNotFoundError:
                continue
            if package == 'torch':
                if (location / 'cudnn64_9.dll').is_file():
                    bins.append(location)
            else:
                bins.extend(location.glob('*/bin'))
        current = os.environ.get('PATH', '').split(os.pathsep)
        os.environ['PATH'] = os.pathsep.join(dict.fromkeys([*(str(p) for p in bins), *current]))
        ort.preload_dlls()
        providers = [
            ('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'HEURISTIC'}),
            'CPUExecutionProvider',
        ]
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.intra_op_num_threads = min(os.cpu_count() or 2, 6)
    return ort.InferenceSession(path, sess_options=opts, providers=providers)


def segment(rgb, name, session):
    inp = session.get_inputs()[0]
    sz = inp.shape[-1] if isinstance(inp.shape[-1], int) else 1024
    x = cv.resize(rgb, (sz, sz), interpolation=cv.INTER_AREA).astype('f') / 255
    if name == 'portrait':
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    else:
        x -= 0.5
    p = session.run([session.get_outputs()[0].name], {inp.name: x.transpose(2, 0, 1)[None]})[
        0
    ].squeeze()
    if p.min() < 0 or p.max() > 1:
        p = 1 / (1 + np.exp(-np.clip(p, -60, 60)))
    return cv.resize(p, rgb.shape[1::-1], interpolation=cv.INTER_LINEAR)


def upright_mask(rgb, angle, opt):
    import onnxruntime as ort

    path = model(opt.model)
    cpu = ['CPUExecutionProvider']
    session = None
    if opt.cuda and 'CUDAExecutionProvider' in ort.get_available_providers():
        try:
            session = segmentation_session(path, ['CUDAExecutionProvider', *cpu])
        except Exception as exc:
            print(f'Falha ao iniciar CUDA: {exc}', flush=True)
    if session is None:
        session = segmentation_session(path, cpu)

    def predict(image):
        nonlocal session
        try:
            prediction = segment(image, opt.model, session)
        except Exception:
            if 'CUDAExecutionProvider' not in session.get_providers():
                raise
            session = segmentation_session(path, cpu)
            prediction = segment(image, opt.model, session)
        if opt.cuda and 'CUDAExecutionProvider' not in session.get_providers():
            opt.used_cpu_fallback = True
        return prediction

    h, w = rgb.shape[:2]
    side = min(1800, round(math.hypot(h, w)))
    matrix = affine(rgb.shape, angle, side)
    view = cv.warpAffine(rgb, matrix, (side, side))
    pred = predict(view)
    a = cv.warpAffine(pred, cv.invertAffineTransform(matrix), (w, h))
    if np.mean((a > 0.19) & (a < 0.81)) > 0.16:
        print('Uncertain crop. Comparing two orientations. Review --preview.')
        b = predict(rgb)
        a = np.minimum(
            np.clip(a * 1.6, 0, 1), np.maximum(smooth((a - 0.70) / 0.14), smooth((b - 0.03) / 0.19))
        )
        _, labels, stats, _ = cv.connectedComponentsWithStats((a > 0.45).astype('uint8'))
        region = (stats[labels, cv.CC_STAT_AREA] >= 0.025 * h * w) & (labels != 0)
        a *= mean(cv.dilate(region.astype('f'), np.ones((7, 7), 'uint8')), 2)
    if opt.used_cpu_fallback:
        print('CUDA unavailable. Crop processed on the CPU.', flush=True)
    elif opt.cuda:
        opt.used_cuda = True
        print('Crop processed with CUDA.', flush=True)
    return a


def clean(a):
    # A interpolação contra o exterior da foto pode reduzir o alfa da margem.
    for turn in range(4):
        b = np.rot90(a, turn)
        for i in range(5):
            b[:, i] = np.maximum(b[:, i], b[:, 5] * 0.99)
    # Refinar os vazios fechados com baixa confiança do primeiro plano.
    count, labels, stats, _ = cv.connectedComponentsWithStats((a < 0.957).astype('uint8'))
    interior = np.zeros(count, bool)
    interior[labels[a < 0.28]] = True
    for margin in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        interior[margin] = False
    interior[0] = False
    keep = interior[labels]
    a[keep] = smooth((a[keep] - 0.915) / 0.042)
    return np.clip((a - 0.14) / 0.75, 0, 1)


def mean(x, r):
    k = 2 * max(1, int(round(r))) + 1
    return cv.blur(x, (k, k))


def matte(y, a, scale):
    # Filtro guiado com regularização nos detalhes de baixa amplitude.
    r = max(2, scale * 0.009)
    mu, p = mean(y, r), mean(a, r)
    coef = (mean(a * y, r) - mu * p) / (np.maximum(0, mean(y * y, r) - mu * mu) + 80)
    refined = mean(coef, r) * y + mean(p - coef * mu, r)
    return np.clip((0.65 * a + 0.35 * refined - 0.035) / 0.93, 0, 1).astype('f')


def tones(y, alpha, scale, intensity):
    """Ajusta contraste em várias escalas usando o primeiro plano como referência."""
    def low(radius):
        k = max(1, round(radius * scale / 620))
        n, d = y * alpha, alpha
        for _ in range(3):
            n, d = mean(n, k), mean(d, k)
        return n / np.maximum(d, 1e-5)

    sample = y[::4, ::4][alpha[::4, ::4] > 0.7]
    if sample.size < 10:
        raise ValueError('The mask is empty or too small. Check --mask.')
    black, white = np.percentile(sample, [0.6, 99.6])
    gain = np.clip(220 / max(white - black, 1), 0.83, 1.32)
    base = low(1)
    mid, broad, light = low(4), low(18), low(68)
    value = np.maximum(0, (base - 0.48 * black) * gain)
    lifted = 18 + 246 * (1 - np.exp(-value / 139))
    detail = y - base
    fine = detail * (0.72 + 1.18 * smooth(np.abs(detail) / 6))
    contrast = fine + 0.48 * (base - mid) + 0.42 * (mid - broad) + 0.24 * (broad - light)
    z = lifted + intensity * contrast * (1 - 0.56 * smooth((base - 125) / 85))
    return (
        np.clip(z, 30, 222)
        + 16 * np.tanh(np.minimum(0, z - 30) / 16)
        + 24 * np.tanh(np.maximum(0, z - 222) / 24)
    )


def extend(gray, alpha, faces, mat, scale, enabled):
    # Trabalhar em cada margem como se fosse a direita. Nunca escrever
    # dentro da foto. Browse textura opaca junto ao corte superior.
    pad = max(8, int(0.53 * scale))
    g, a = np.pad(gray, pad), np.pad(alpha, pad)
    h, w = gray.shape
    centers = np.array([[x + fw / 2, y + fh / 2] for x, y, fw, fh in faces], dtype='f')
    if len(centers):
        centers = (
            centers @ cv.invertAffineTransform(mat)[:, :2].T + cv.invertAffineTransform(mat)[:, 2]
        )
    for turn in range(4):
        yg, ag = np.rot90(g, turn), np.rot90(a, turn)
        im, mask = yg[pad:-pad, pad:-pad], ag[pad:-pad, pad:-pad]
        length, width = im.shape
        tangent = [(0, 1), (-1, 0), (0, -1), (1, 0)][turn]
        reverse = np.dot(mat[1, :2], tangent) < 0
        if reverse:
            im, mask, yg, ag = im[::-1], mask[::-1], yg[::-1], ag[::-1]
        edge = mask[:, -2] > 0.48
        if not edge.any():
            continue
        runs = np.flatnonzero(np.diff(np.r_[False, edge, False])).reshape(-1, 2)
        for start, end in runs.tolist():
            n = end - start
            if n < 10:
                continue
            near = False
            for (x, y), (_, _, fw, fh) in zip(centers, faces):
                pos, gap = [(y, w - x), (w - 1 - x, h - y), (h - 1 - y, x), (x, y)][turn]
                if reverse:
                    pos = length - 1 - pos
                if gap < 0.84 * fw and start - 0.12 * fh < pos < end + 0.12 * fh:
                    near = True
            if near:
                print('Warning: the edge is close to a face. Check the preview.')
            if not enabled:
                fade = min(width // 4, max(4, int(scale * (0.045 if near else 0.22))))
                if fade:
                    mask[start:end, -fade:] *= smooth(np.linspace(1, 0, fade, dtype='f'))
                continue
            s = min(pad, int(0.32 * n), int(0.39 * scale), width // 3)
            if s < 5:
                continue
            t, d = np.ogrid[:n, :s]
            t = t.astype('f') / n
            d = d.astype('f') + 1
            radius = s * np.sin(np.pi * (t + 0.5 / n)) ** 0.76
            q = d / np.maximum(1, radius)
            opacity = smooth((radius - d + 1) / max(3, s * 0.10))
            strip = im[start:end, -1:]
            # Se a margem cruza a cabeça, escolher uma faixa escura do
            # cabelo acima dela. Nunca replicar olhos, boca ou nariz.
            if near and n > 0.42 * scale:
                axis = np.clip(width - 1 - (0.07 + 0.45 * t) * scale, 0, width - 1)
                cols = axis.astype(int).ravel()
                top = max(0, start - int(0.23 * scale))
                stop = min(length, start + int(0.18 * n))
                samples = mask[top:stop, cols] > 0.88
                first = samples.argmax(0) + top
                first = mean(first.astype('f')[:, None], max(2, n // 50))
                sx = np.broadcast_to(axis, (n, s)).copy()
                sy = first + (0.045 + 0.14 * (1 - np.minimum(q, 1))) * scale
                sy = np.minimum(sy, start + 0.19 * n).astype('f')
                tex = cv.remap(im, sx, sy, cv.INTER_CUBIC, borderMode=cv.BORDER_REPLICATE)
                ok = cv.remap(mask, sx, sy, cv.INTER_LINEAR) > 0.9
                dark = tex[ok]
                if dark.size and np.median(dark) < np.median(im[mask > 0.8]) * 1.12:
                    base = np.median(dark)
                    tex = np.where(ok, tex, base)
                    blend = smooth(
                        d / (0.035 * scale + 1 + 0.045 * scale * smooth((strip - base) / 70))
                    )
                    samples = cv.remap(
                        im,
                        np.full_like(sx, width - 2),
                        np.clip(start + t * n + 0.38 * d, 0, length - 1),
                        cv.INTER_LINEAR,
                    )
                    fill = samples + (tex - samples) * blend
                else:
                    fill = np.broadcast_to(strip, (n, s))
                    opacity *= 1 - smooth(d / max(2, 0.06 * scale))
            else:
                # Desvanecer rapidamente cortes nas roupas.
                fill = im[start:end, -s:][:, ::-1]
                opacity *= 1 - smooth(d / max(2, 0.55 * s))
            dest = np.s_[pad + start : pad + end, pad + width : pad + width + s]
            yg[dest] = fill
            ag[dest] = opacity * mean(mask[start:end, -1:], 2)
    return g, a, pad


def frame(shape, angle, faces, side, alpha, opt):
    """Calcula centro e largura do enquadramento nas coordenadas da foto rotacionada."""
    diag = math.hypot(*shape[:2])
    mat = affine(shape, angle, diag)
    boxes = faces[:, :4].astype('f') * (diag / side)
    thumb = cv.warpAffine(alpha, affine(shape, angle, 800), (800, 800))
    yy, xx = np.where(thumb > 0.53)
    if not len(xx):
        raise ValueError('No foreground was found.')
    if len(boxes):
        x, y, w, h = boxes.T
        size = float(np.median(h))
        cx = (min(x) + max(x + w)) / 2
        top = float(min(y) - 0.33 * size)
        nearby = abs(xx * diag / 800 - cx) < (max(x + w) - min(x)) / 2 + 0.25 * size
        if np.any(nearby):
            top = np.clip(
                np.percentile(yy[nearby], 0.4) * diag / 800,
                min(y) - 0.6 * size,
                min(y) - 0.15 * size,
            )
        span = max((max(x + w) - min(x)) / 0.71, 2.16 * size, (max(y + h) - top) / 0.64)
        cy = top + 0.425 * span
    else:
        print('Sem rosto detectado. Usando o primeiro plano. Confira --rotate e --mask.')
        x, y = np.percentile(xx, [1, 99]) * diag / 800, np.percentile(yy, [1, 99]) * diag / 800
        cx, cy = np.mean(x), np.mean(y)
        span = max(np.ptp(x), np.ptp(y)) * 1.21
        size = span * 0.3
    span = float(span / opt.zoom)
    cx += opt.shift[0] * span
    cy += opt.shift[1] * span
    return mat, boxes, float(cx), float(cy), span, float(size)


def chunk(f, kind, data):
    f.write(struct.pack('>I', len(data)) + kind)
    f.write(data)
    f.write(struct.pack('>I', zlib.crc32(data, zlib.crc32(kind))))


def export(path, n, gray, a, mat, boxes, cx, cy, span, pad, preview, progress=None):
    """Grava o retrato em blocos de linhas, com luminância e alfa de 16 bits por canal."""
    # Uma única amostragem bicúbica da luminância pré-multiplicada e do alfa.
    inv = cv.invertAffineTransform(mat).astype('f')
    gray *= a
    enc = zlib.compressobj(4)
    coord = (np.arange(n, dtype='f') + 0.5 - n / 2) / n
    dx = coord[None, :]
    px = cx + span * dx
    if preview:
        mini = np.zeros((n, n), np.uint8)
    with path.open('wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n')
        chunk(f, b'IHDR', struct.pack('>IIBBBBB', n, n, 16, 4, 0, 0, 0))
        for row in range(0, n, 128):
            dy = coord[row : row + 128, None]
            py = cy + span * dy
            u = inv[0, 0] * px + inv[0, 1] * py + inv[0, 2] + pad
            v = inv[1, 0] * px + inv[1, 1] * py + inv[1, 2] + pad
            opacity = cv.remap(a, u, v, cv.INTER_CUBIC)
            lum = cv.remap(gray, u, v, cv.INTER_CUBIC) / np.maximum(opacity, 1e-5)
            radial = 2 * np.hypot(dx, dy)
            fade = smooth((radial - 0.7) / 0.3)
            for x, y, w, h in boxes:
                if py[-1, 0] < y - 0.3 * h or py[0, 0] > y + 1.3 * h:
                    continue
                dist = np.hypot((px - x - 0.5 * w) / (0.57 * w), (py - y - 0.5 * h) / (0.57 * h))
                fade *= smooth((dist - 1) / 0.31)
            opacity = np.clip(opacity, 0, 1) * (1 - fade) * smooth((1 - radial) / 0.06)
            lum = np.clip(lum, 0, 255)
            if preview:
                mini[row : row + len(dy)] = np.rint(128 + (lum - 128) * opacity).astype('uint8')
            values = np.empty((*opacity.shape, 2), dtype='>u2')
            values[:, :, 0] = np.rint(lum * 257)
            values[:, :, 1] = np.rint(opacity * 65535)
            raw = values.view('uint8').reshape(len(dy), 4 * n)
            # Filtro Sub do PNG: cada byte é relativo ao mesmo canal do pixel anterior.
            # Luminância e alfa de 16 bits ocupam juntos quatro bytes por pixel.
            filtered = np.ones((len(dy), 4 * n + 1), np.uint8)
            filtered[:, 1:5] = raw[:, :4]
            np.subtract(raw[:, 4:], raw[:, :-4], out=filtered[:, 5:])
            data = enc.compress(filtered.tobytes())
            if data:
                chunk(f, b'IDAT', data)
            if progress:
                rows_done = row + len(dy)
                progress(60 + 36 * rows_done // n, f'Gravando PNG ({rows_done} de {n} linhas)…')
        chunk(f, b'IDAT', enc.flush())
        chunk(f, b'IEND', b'')
    if preview:
        p = Image.fromarray(mini)
        p.thumbnail((1400, 1400))
        p.save(preview)


def validate(path, n):
    with path.open('rb') as f:
        if f.read(29) != b'\x89PNG\r\n\x1a\n\0\0\0\rIHDR' + struct.pack(
            '>IIBBBBB', n, n, 16, 4, 0, 0, 0
        ):
            raise ValueError('Invalid header.')
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        a = im.getchannel('A')
        if (
            any(a.getpixel((x, y)) for x in (0, n - 1) for y in (0, n - 1))
            or a.getextrema()[1] == 0
        ):
            raise ValueError('Alfa fora do esperado.')


def portrait_output(opt):
    """Valida o enquadramento e protege as entradas contra sobrescrita."""
    if not 0 < opt.angle <= 180:
        raise ValueError('Angular width must be greater than 0° and no more than 180°.')
    if not all(math.isfinite(v) for v in (*opt.shift, opt.detail)) or (
        opt.rotate is not None and not math.isfinite(opt.rotate)
    ):
        raise ValueError('Use finite values for rotation, shifts, and details.')
    n = opt.resolution if opt.resolution is not None else max(128, round(64 * opt.angle))
    if not 128 <= n <= 16384 or not 0.2 <= opt.zoom <= 5 or not 0 <= opt.min_face <= 1:
        raise ValueError('Resolution must be 128–16384, zoom 0.2–5, and minimum face 0–1.')
    path = opt.output or Path(f'Portrait_HeightMap_{n}x{n}_16bit.png')
    protected = [opt.foto.resolve()]
    if opt.mask:
        protected.append(opt.mask.resolve())
    for dest in (path, opt.preview):
        if dest:
            if dest.resolve() in protected or (dest.exists() and not opt.force):
                raise ValueError(
                    f'Destination already in use: {dest}. Choose another name or use --force to replace it.'
                )
            protected.append(dest.resolve())
            dest.parent.mkdir(exist_ok=True, parents=True)
    return n, path


def read_portrait(path: Path):
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src)
        rgb = np.array(im.convert('RGB'))
        alpha = np.asarray(im.convert('RGBA').getchannel('A'), dtype='f') / 255
    if min(rgb.shape[:2]) < 64 or max(rgb.shape[:2]) > 18000:
        raise ValueError('A foto deve ter entre 64 e 18000 pixels por eixo.')
    return rgb, alpha


def portrait_alpha(rgb, alpha, angle, opt):
    """Prioriza a máscara manual, seguida do alfa da foto e do recorte automático."""
    if opt.mask:
        with Image.open(opt.mask) as mask:
            if mask.size != rgb.shape[1::-1]:
                raise ValueError('The mask must have the same size as the oriented photo.')
            alpha *= np.asarray(mask.convert('L'), dtype='f') / 255
    elif alpha.min() > 0.99:
        alpha = clean(upright_mask(rgb, angle, opt))
    return alpha


def process_portrait(opt: argparse.Namespace, progress: ProgressCallback | None = None) -> Path:
    """Executa o mesmo tratamento para Tkinter e CLI. Só publica o PNG validado."""

    def report(percent, label):
        if progress:
            progress(percent, label)

    report(0, 'Reading the photo…')
    opt.used_cpu_fallback = False
    opt.used_cuda = False
    n, path = portrait_output(opt)
    rgb, alpha = read_portrait(opt.foto)
    report(5, 'Detecting faces and orientation…')
    angle, faces, side = orient(rgb, opt.rotate, opt.min_face)
    print(f'{len(faces)} face(s). Rotation {angle:.1f}°. Output {n} × {n}.', flush=True)
    report(15, 'Preparando o recorte do primeiro plano…')
    alpha = portrait_alpha(rgb, alpha, angle, opt)
    report(40, 'Calculando o enquadramento…')
    mat, boxes, cx, cy, span, size = frame(rgb.shape, angle, faces, side, alpha, opt)
    y = cv.transform(rgb.astype('f'), np.float32([[0.34, 0.55, 0.11]]))
    del rgb
    if y.ndim == 3:
        y = y[:, :, 0]
    report(45, 'Refining transparency…')
    alpha = matte(y, alpha, size)
    report(48, 'Adjusting portrait tones…')
    gray = tones(y, alpha, size, opt.detail)
    del y
    report(55, 'Treating edges…')
    g, a, pad = extend(gray, alpha, boxes, mat, size, not opt.no_extend)
    del gray, alpha
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        report(60, 'Gravando PNG…')
        export(tmp, n, g, a, mat, boxes, cx, cy, span, pad, opt.preview, progress)
        del g, a
        report(97, 'Validando o PNG…')
        validate(tmp, n)
        tmp.replace(path)
        report(100, 'Portrait saved.')
    finally:
        tmp.unlink(missing_ok=True)
    print('PNG Gray + Alpha, 16 bits por canal:', path.resolve())

    return path


# Lunar composition, projection, and tone normalization


class MoonMaps(NamedTuple):
    """Mapas equiretangulares alinhados, indexados por latitude e longitude."""

    light: np.ndarray  # Luminosidade de 0 a 1 para calcular a espessura da parede.
    relief: np.ndarray  # Deslocamento externo expresso como fração do raio.


class PreparedMoon(NamedTuple):
    """Resultado reutilizado ao alternar o relevo do STL sem reprojetar a foto."""

    light: np.ndarray
    relief: np.ndarray
    portrait_relief: np.ndarray | None = None

    def maps_for_mesh(self, external: bool) -> MoonMaps:
        if external and self.portrait_relief is not None:
            return MoonMaps(self.light, self.relief + self.portrait_relief)
        return MoonMaps(self.light, self.relief)


def read_image(path, flags):
    data = np.fromfile(path, dtype=np.uint8)
    result = cv.imdecode(data, flags)
    if result is None:
        raise ValueError(f'Could not read {path}.')
    return result


def unit_gray(data):
    if data.ndim == 3:
        data = cv.cvtColor(data, cv.COLOR_BGR2GRAY)
    if data.dtype not in (np.uint8, np.uint16):
        raise ValueError('Use mapas de 8 ou 16 bits sem sinal.')
    return data.astype('f') / np.iinfo(data.dtype).max


def read_lunar_map(path: Path, size):
    if path.suffix.lower() == '.gif':
        with Image.open(path) as image:
            data = np.asarray(image.convert('L'))
    else:
        data = read_image(path, cv.IMREAD_UNCHANGED)
    if data.shape[1] != 2 * data.shape[0]:
        raise ValueError(
            f'The lunar map must be equirectangular with a 2:1 ratio. Check {path.name}.'
        )
    return unit_gray(cv.resize(data, size, interpolation=cv.INTER_AREA))


def read_projection_photo(photo_path: Path):
    """Premultiplies luminance by alpha so transparent edges interpolate correctly."""
    with Image.open(photo_path) as src:
        rotate_exif = src.getexif().get(274, 1) != 1
        if rotate_exif or src.format not in ('PNG', 'TIFF'):
            rgba = np.asarray(ImageOps.exif_transpose(src).convert('RGBA'))
            photo = cv.cvtColor(rgba, cv.COLOR_RGBA2BGRA)
        else:
            photo = read_image(photo_path, cv.IMREAD_UNCHANGED)
    lum = unit_gray(photo)
    alpha = (
        photo[:, :, 3].astype('f') / np.iinfo(photo.dtype).max
        if photo.ndim == 3 and photo.shape[2] == 4
        else np.ones_like(lum)
    )
    del photo
    lum *= alpha
    return lum, alpha


LUNAR_SITES = {
    'Center of the visible face': (0, 0),
    'Copernicus crater': (9.62, -20.08),
    'Plato crater': (51.62, -9.38),
    'Tycho crater': (-43.30, -11.22),
    'Tsiolkovskiy crater': (-20.38, 128.97),
}


def validate_center(latitude, longitude):
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError('Latitude must be between −90° and 90°, and longitude between −180° and 180°.')


def project_photo(lum, alpha, light, angle, progress: ProgressCallback | None = None,
                  *, latitude=0, longitude=0):
    """Projeta em blocos para limitar memória e coleta as distribuições de tons locais."""
    height, width = light.shape
    h, w = lum.shape
    lon = ((np.arange(width, dtype='f') + 0.5) / width - 0.5) * (2 * np.pi)
    sin_lon = np.sin(lon - math.radians(longitude))
    cos_lon = np.cos(lon - math.radians(longitude))
    tilt = math.radians(latitude)
    north, equator = math.sin(tilt), math.cos(tilt)
    scale = w / (2 * math.sin(math.radians(angle / 2)))
    projected = np.zeros_like(light)
    coverage = np.zeros_like(light)
    bins = 4096
    photo_hist = np.zeros(bins)
    moon_hist = np.zeros(bins)
    for row in range(0, height, 64):
        if progress:
            progress(
                45 + 45 * row // height, f'Projecting the photo onto the Moon ({row} de {height} linhas)…'
            )
        end = min(row + 64, height)
        lat = (0.5 - (np.arange(row, end, dtype='f') + 0.5) / height)[:, None] * np.pi
        # Base local da foto: leste à direita, norte no topo, centro voltado à câmera.
        meridian = np.cos(lat) * cos_lon
        x = (w - 1) / 2 + scale * np.cos(lat) * sin_lon
        y = (h - 1) / 2 - scale * (equator * np.sin(lat) - north * meridian)
        front = equator * meridian + north * np.sin(lat) >= 0
        mask = cv.remap(alpha, x, y, cv.INTER_LINEAR) * front
        coverage[row:end] = mask
        visible = mask > 0
        if not visible.any():
            continue
        tones = projected[row:end]
        np.divide(cv.remap(lum, x, y, cv.INTER_LINEAR), mask, out=tones, where=visible)
        # Cada amostra pesa pela transparência e pela área que ocupa na esfera.
        weights = (mask * np.cos(lat))[visible]
        for values, hist in ((tones, photo_hist), (light[row:end], moon_hist)):
            indices = np.rint(values[visible].clip(0, 1) * (bins - 1)).astype(np.int32)
            hist += np.bincount(indices, weights=weights, minlength=bins)

    return projected, coverage, photo_hist, moon_hist


def match_lunar_tones(projected, photo_hist, moon_hist):
    """Ajusta a imagem projetada no próprio array antes de aplicar a opacidade."""

    def percentiles(hist):
        cdf = hist.cumsum()
        return np.searchsorted(cdf, cdf[-1] * np.array([0.1, 0.5, 0.9])) / (hist.size - 1)

    low, mid, high = percentiles(photo_hist)
    moon_low, moon_mid, moon_high = percentiles(moon_hist)
    # Limitar o ganho evita amplificar ruído ou apagar detalhes em regiões uniformes.
    gain = np.clip((moon_high - moon_low) / (high - low), 0.25, 3) if high > low else 1.0
    projected -= mid
    projected *= gain
    projected += moon_mid
    np.clip(projected, 0, 1, out=projected)
    return moon_mid


def prepare_moon(
    height_path: Path,
    albedo_path: Path,
    photo_path: Path | None,
    angle: float,
    opacity: float,
    width: int = 4096,
    progress: ProgressCallback | None = None,
    *, latitude=0, longitude=0,
) -> PreparedMoon:
    """Combina a foto com a Lua. O ângulo é a largura equatorial em graus e a opacidade é percentual."""
    if not 0 < angle <= 180 or not 0 <= opacity <= 100:
        raise ValueError(
            'A largura deve estar entre 0 (exclusivo) e 180°, e a opacidade entre 0 e 100%.'
        )
    validate_center(latitude, longitude)
    size = (width, width // 2)
    if progress:
        progress(0, 'Reading the height map…')
    relief = read_lunar_map(height_path, size)
    # Escala relativa para mapas de elevação sem metadados de unidades.
    relief -= relief.min()
    relief *= 0.012 / max(float(relief.max()), 1e-10)
    relief -= relief.mean()
    if progress:
        progress(20, 'Reading the albedo map…')
    light = read_lunar_map(albedo_path, size)
    if opacity == 0:
        return PreparedMoon(light, relief)
    if photo_path is None:
        raise ValueError('Treat or import a photo to use opacity above zero.')
    if progress:
        progress(35, 'Reading the photo for projection…')
    lum, alpha = read_projection_photo(photo_path)
    projected, coverage, photo_hist, moon_hist = project_photo(
        lum, alpha, light, angle, progress, latitude=latitude, longitude=longitude
    )
    if not photo_hist.any():
        return PreparedMoon(light, relief)
    if progress:
        progress(90, 'Matching portrait tones and composing the surface…')
    neutral_tone = match_lunar_tones(projected, photo_hist, moon_hist)
    coverage *= opacity / 100
    light += coverage * (projected - light)
    relief *= 1 - coverage
    # Reutiliza o buffer da projeção para guardar o baixo-relevo optional do STL.
    # As duas paredes usam o mesmo mapa selenográfico, visto de fora.
    np.subtract(neutral_tone, projected, out=projected)
    projected *= coverage
    projected *= 0.024
    return PreparedMoon(light, relief, projected)


def compose_moon(
    height_path,
    albedo_path,
    photo_path,
    angle,
    opacity,
    width=4096,
    *,
    external_portrait_relief=False,
    latitude=0, longitude=0,
) -> MoonMaps:
    prepared = prepare_moon(height_path, albedo_path, photo_path, angle, opacity, width,
                            latitude=latitude, longitude=longitude)
    return prepared.maps_for_mesh(external_portrait_relief)


def sample_map(data, lon, lat):
    """Amostra o mapa por ângulos em radianos, com longitude contínua na emenda."""
    h, w = data.shape
    x, y = np.broadcast_arrays(
        (lon / (2 * np.pi) + 0.5) * w - 0.5, np.clip((0.5 - lat / np.pi) * h - 0.5, 0, h - 1)
    )
    return cv.remap(data, x.astype('f'), y.astype('f'), cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)


# Previews with the same orientation used by the composed image and printed part


def lunar_coordinates(east, up, front, latitude, longitude):
    """Converte eixos da peça (direita, topo, frente do retrato) em ângulos lunares."""
    tilt = math.radians(latitude)
    north, equator = math.sin(tilt), math.cos(tilt)
    lon = math.radians(longitude) + np.arctan2(east, equator * front - north * up)
    lat = np.arcsin(np.clip(equator * up + north * front, -1, 1))
    return lon, lat


def front_view_grid(size: int, latitude=0, longitude=0):
    """Converte a vista ortográfica local em longitude e latitude do mapa lunar."""
    axis = (np.arange(size, dtype='f') + 0.5 - size / 2) / (size * 0.45)
    x, y = np.meshgrid(axis, -axis)
    z2 = 1 - x * x - y * y
    z = np.sqrt(np.maximum(0, z2))
    lon, lat = lunar_coordinates(x, y, z, latitude, longitude)
    return x, y, z, z2 >= 0, lon, lat


def moon_preview(light, relief, latitude=0, longitude=0):
    _, _, z, visible, lon, lat = front_view_grid(400, latitude, longitude)
    values = sample_map(light, lon, lat)
    depth = sample_map(relief, lon, lat)
    shading = np.clip(0.9 + 0.1 * z - 65 * np.gradient(depth, axis=1), 0.65, 1.1)
    return Image.fromarray(
        np.where(visible, np.clip(values * shading * 255, 0, 255), 32).astype('uint8')
    )


def wall_thickness(light, minimum_mm, maximum_mm):
    """Converte luminosidade normalizada em espessura radial: branco = mínimo."""
    return maximum_mm - (maximum_mm - minimum_mm) * light


def print_preview(maps, external, illuminated, diameter_cm, opening, thin, thick, size=260,
                  *, latitude=0, longitude=0):
    """Vista frontal dos mapas da peça. A transmissão é uma aproximação visual."""
    x, y, z, visible, lon, lat = front_view_grid(size, latitude, longitude)
    height = sample_map(maps.relief, lon, lat)
    if external and maps.portrait_relief is not None:
        height += sample_map(maps.portrait_relief, lon, lat)
    if illuminated:
        thickness = wall_thickness(sample_map(maps.light, lon, lat), thin, thick)
        brightness = 255 * np.exp(-0.55 * thickness)
    else:
        # Normais da superfície, iluminada do alto à esquerda. O albedo não
        # entra nesta vista: em material opaco, o retrato só aparece em relevo.
        points = np.stack((x, y, z), axis=-1) * (1 + height[..., None])
        normals = np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1))
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
        diffuse = normals @ np.array([-0.72, 0.49, 0.49], dtype='f')
        brightness = 55 + 185 * np.clip(diffuse, 0, 1)
    relief = maps.maps_for_mesh(external).relief
    scale = diameter_cm * 5 / (1 + float(relief.max()))
    visible &= y * (1 + height) * scale >= base_cut_height(relief, scale, thick, opening)
    return Image.fromarray(np.where(visible, brightness, 32).astype('uint8'))


# Shell geometry and STL export


def shell_scale(relief, diameter_cm, thin, thick, opening, segments):
    """Validação comum à prévia e à exportação; devolve a escala radial em mm."""
    radius = diameter_cm * 5
    if not 0 < thin <= thick or not 0 < opening / 2 < radius or not 96 <= segments <= 2048:
        raise ValueError(
            'Check the diameter, wall thickness, opening, and mesh resolution (96–2048).'
        )
    factor = radius / (1 + float(relief.max()))
    if factor * (1 + float(relief.min())) - thick <= opening / 2:
        raise ValueError('The wall and opening are too large for this diameter.')
    return factor


def base_cut_height(relief, scale, thick, opening):
    """Plano horizontal onde até a menor esfera interna comporta o furo nominal."""
    inner_radius = scale * (1 + float(relief.min())) - thick
    return -math.sqrt(inner_radius**2 - (opening / 2)**2)


def build_shell_surfaces(maps, diameter_cm, thin, thick, opening, segments, *, center=(0, 0)):
    """Calcula os anéis das duas superfícies e seus polos em milímetros."""
    light, relief = maps
    factor = shell_scale(relief, diameter_cm, thin, thick, opening, segments)
    radius = diameter_cm * 5
    lon = np.linspace(-np.pi, np.pi, segments, endpoint=False)[None, :]

    def radial(lat, inside):
        # Amostrar o globo já orientado antes do corte mantém o retrato de pé sobre o furo.
        if center == (0, 0):
            map_lon, map_lat = lon, lat
        else:
            cos_lat = np.cos(lat)
            map_lon, map_lat = lunar_coordinates(cos_lat * np.sin(lon), np.sin(lat),
                                                 cos_lat * np.cos(lon), *center)
        r = factor * (1 + sample_map(relief, map_lon, map_lat))
        if inside:
            r -= wall_thickness(sample_map(light, map_lon, map_lat), thin, thick)
        return r

    def surface(inside):
        plane = base_cut_height(relief, factor, thick, opening)
        lo = np.full_like(lon, -np.pi / 2)
        hi = np.zeros_like(lon)
        # Interseção de cada meridiano com o mesmo plano paralelo à mesa.
        for _ in range(27):
            mid = (lo + hi) / 2
            below = radial(mid, inside) * np.sin(mid) < plane
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        start = (lo + hi) / 2
        rows = segments // 2
        lat = start + (np.pi / 2 - start) * np.arange(rows)[:, None] / rows
        r = radial(lat, inside)
        xy = r * np.cos(lat)
        z = np.maximum(r * np.sin(lat) - plane, 0)
        z[0] = 0
        if inside:
            # Transição interna até o furo circular; o anel plano fecha a parede na mesa.
            blend = np.clip(1 - z / thick, 0, 1)
            xy -= (xy[0].copy() - opening / 2) * blend**2
            xy[0] = opening / 2
        rings = np.stack((xy * np.cos(lon), xy * np.sin(lon), z), axis=-1)
        pole = [0, 0, radial(np.pi / 2, inside).mean() - plane]
        return rings, pole

    outer, top = surface(False)
    # Ajustar a largura impressa da malha já amostrada, mantendo o furo em mm.
    for _ in range(3):
        measured = np.ptp(outer[:, :, :2].reshape(-1, 2), axis=0).max()
        if abs(measured - 2 * radius) < 0.001:
            break
        factor *= 2 * radius / measured
        outer, top = surface(False)
    inner, ceiling = surface(True)
    return outer, top, inner, ceiling


def shell_triangle_blocks(surfaces):
    """Triangulação comum à prévia e ao STL, com as normais internas voltadas à cavidade."""
    outer, top, inner, ceiling = surfaces
    def block(a, b, c):
        return np.stack(np.broadcast_arrays(a, b, c), axis=-2).reshape(-1, 3, 3)

    for rings, pole, inside in ((outer, top, False), (inner, ceiling, True)):
        for row, upper in zip(rings[:-1], rings[1:]):
            nxt, up_next = np.roll(row, -1, axis=0), np.roll(upper, -1, axis=0)
            if inside:
                yield block(row, up_next, nxt)
                yield block(row, upper, up_next)
            else:
                yield block(row, nxt, up_next)
                yield block(row, up_next, upper)
        last = rings[-1]
        nxt = np.roll(last, -1, axis=0)
        yield block(nxt if inside else last, last if inside else nxt, pole)
    a, b = outer[0], inner[0]
    an, bn = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    yield block(an, a, b)
    yield block(an, b, bn)


class MeshPreview(NamedTuple):
    triangles: np.ndarray
    normals: np.ndarray
    radius: float

    @classmethod
    def build(cls, maps, diameter, thin, thick, opening, segments, *, center=(0, 0)):
        surfaces = build_shell_surfaces(maps, diameter, thin, thick, opening, min(segments, 144),
                                        center=center)
        triangles = np.concatenate(list(shell_triangle_blocks(surfaces))).astype('f')
        triangles[:, :, 2] -= triangles[:, :, 2].max() / 2
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
        return cls(triangles, normals, diameter * 5)

    def render(self, latitude, longitude, zoom, size=300):
        lat, lon = np.radians([latitude, longitude])
        east = np.array([-np.sin(lon), np.cos(lon), 0], dtype='f')
        front = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)], dtype='f')
        up = np.cross(front, east)
        visible = self.normals @ front > 0
        faces = self.triangles[visible]
        depth = (faces @ front).mean(axis=1)
        pixels = faces @ np.stack([east, -up], axis=1)
        pixels = np.rint(size / 2 + pixels * (size * .45 * zoom / self.radius)).astype('int32')
        light = -.42 * east + .56 * up + .71 * front
        shades = (64 + 181 * np.clip(self.normals[visible] @ light, 0, 1)).astype('uint8')
        image = np.full((size, size), 32, dtype='uint8')
        for i in np.argsort(depth):
            cv.fillConvexPoly(image, pixels[i], int(shades[i]))
        return Image.fromarray(image)


def write_shell(path, maps, diameter_cm, thin, thick, opening, segments, *, center=(0, 0)):
    """Grava um STL binário em mm. Apenas o diâmetro externo é recebido em cm."""
    surfaces = build_shell_surfaces(maps, diameter_cm, thin, thick, opening, segments, center=center)
    record = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    count = 4 * len(surfaces[0]) * segments

    with path.open('wb') as stream:
        stream.write(b'Lithophane Moon Generator - mm'.ljust(80, b'\0') + struct.pack('<I', count))
        for verts in shell_triangle_blocks(surfaces):
            normal = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
            block = np.zeros(len(verts), dtype=record)
            block['normal'] = normal / np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-20)
            block['vertices'] = verts
            stream.write(block.tobytes())


# Tkinter graphical interface


class MoonApp:
    """Coordena os controles do Tkinter e entrega o cálculo às funções de processamento."""

    def __init__(self, root, folder=None):
        self.root = root
        self.folder = Path(folder).resolve() if folder else Path(__file__).resolve().parent
        self.photos_dir = self.folder / 'photos'
        self.exports_dir = self.folder / 'exports'
        for directory in ('assets', 'photos', 'exports'):
            (self.folder / directory).mkdir(exist_ok=True)
        # Instâncias simultâneas não devem sobrescrever nem apagar o retrato umas das outras.
        self.session_temp = tempfile.TemporaryDirectory(prefix='lunar-lithophane-')
        self.default_output = Path(self.session_temp.name) / 'Portrait treated.png'
        self.defaults = {}
        self.vars = {}
        self.treated = None
        self.maps = None
        self.has_moon_preview = False
        self.print_preview_job = None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.busy = False
        root.title('Lithophane Moon Generator')
        root.minsize(700, 510)
        self.progress_hide_job = None
        self.configure_styles()
        self._build_status_area()
        self._build_workspace()
        for key, var in self.vars.items():
            var.trace_add('write', lambda *_, k=key: self.changed(k))
        self.show_source_photo()
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after_idle(self.verify_assets)

    def configure_styles(self):
        # Clam permite aplicar a mesma cor de ação no Windows e mantém o foco do ttk.
        from tkinter import font as tkfont

        style = ttk.Style(self.root)
        style.theme_use('clam')
        base = tkfont.nametofont('TkDefaultFont').actual()
        bold = (base['family'], base['size'], 'bold')
        style.configure(
            'TLabelframe.Label',
            font=(base['family'], base['size'] + 2, 'bold'),
            foreground='#243443',
        )
        style.configure(
            'Primary.TButton',
            background='#185779',
            foreground='white',
            focuscolor='white',
            padding=(10, 5),
            font=bold,
        )
        style.map(
            'Primary.TButton',
            background=[('disabled', '#d9dfe2'), ('pressed', '#103b53'), ('active', '#216789')],
            foreground=[('disabled', '#515d65')],
        )
        style.configure(
            'Quiet.TButton', relief='flat', borderwidth=0, foreground='#425665', padding=(4, 2)
        )
        style.configure('Stale.TLabel', foreground='#884408', font=bold)
        style.configure('Ready.TLabel', foreground='#375c49')
        style.configure('Horizontal.TProgressbar', background='#185779')

    def verify_assets(self):
        assets = self.folder / 'assets'

        def done(_):
            for key, name in zip(('height', 'albedo'), LUNAR_ASSETS):
                if not self.vars[key].get():
                    self.vars[key].set(str(assets / name))
            self.set_maps_open(not self.map_paths_ready())
        self.status.set('Maps are ready. Check the files to begin.')

        if all(lunar_asset_complete(assets / name) for name in LUNAR_ASSETS):
            done(None)
            return
        updates = SimpleQueue()
        self.run(
            'Verificando mapas lunares…',
            lambda: verify_lunar_assets(self.folder, lambda n, msg: updates.put((n, msg))),
            done,
            updates,
        )

    def _build_source_controls(self):
        photo, height, albedo = discover_input_paths(self.folder)
        self.field(
            self.sources,
            'photo',
            'Photo',
            photo,
            patterns=IMAGE_PATTERNS,
        )
        map_fields, self.set_maps_open = self.disclosure(
            self.sources, 'Lunar maps', inline_column=3
        )
        self.field(
            map_fields,
            'height',
            'Height map',
            height,
            patterns=IMAGE_PATTERNS,
        )
        self.field(
            map_fields,
            'albedo',
            'Albedo map',
            albedo,
            patterns=IMAGE_PATTERNS,
        )
        self.set_maps_open(not self.map_paths_ready())

    def map_paths_ready(self):
        return all(Path(self.vars[key].get()).is_file() for key in ('height', 'albedo'))

    def disclosure(self, parent, title, opened=False, inline_column=None):
        """Cria um grupo recolhível e mantém a navegação por teclado do botão Tk."""
        header = ttk.Button(parent, style='Quiet.TButton')
        if inline_column is None:
            header.grid(columnspan=3, sticky='w', pady=2)
        else:
            header.grid(row=0, column=inline_column, sticky='w', padx=4)
        body = ttk.Frame(parent)
        body.grid(columnspan=4 if inline_column is not None else 3, sticky='ew', padx=(8, 0))
        body.columnconfigure(1, weight=1)

        def display(visible):
            header.configure(
                text=('▾ ' if visible else '▸ ') + title, command=lambda: display(not visible)
            )
            if visible:
                body.grid()
            else:
                body.grid_remove()

        display(opened)
        return body, display

    def _build_workspace(self):
        page = ttk.Frame(self.root, padding=10)
        page.pack(fill='both', expand=True)
        page.columnconfigure(0, weight=1)
        page.rowconfigure(0, weight=1)
        canvas = tk.Canvas(page, highlightthickness=0, width=980, height=620)
        canvas.grid(row=0, column=0, sticky='nsew')
        scrollbar = ttk.Scrollbar(page, command=canvas.yview)
        scrollbar.grid(row=0, column=1, sticky='ns')
        canvas.configure(yscrollcommand=scrollbar.set)
        self.workspace = content = ttk.Frame(canvas)
        self.scroll_canvas = canvas
        window = canvas.create_window(0, 0, window=content, anchor='nw')
        self.sources = ttk.LabelFrame(content, text='Files', padding=8)
        self.treatment = ttk.LabelFrame(content, text='Photo treatment', padding=8)
        self.composition = ttk.LabelFrame(content, text='Moon composition', padding=8)
        self.mesh = ttk.LabelFrame(content, text='Generate STL', padding=8)
        for section in (self.sources, self.treatment, self.composition, self.mesh):
            section.columnconfigure(1, weight=1)
        self._build_source_controls()
        self._build_treatment_controls()
        self.compose_fields = ttk.Frame(self.composition)
        self.compose_fields.columnconfigure(1, weight=1)
        self.compose_fields.grid(row=0, column=0, sticky='new')
        self._build_composition_controls()
        self.add_reset_button(
            self.compose_fields,
            'portrait and composition',
            (self.treatment_fields, self.advanced_fields, self.compose_fields),
        )
        self._build_mesh_controls()
        for row, section in enumerate((self.sources, self.treatment, self.composition, self.mesh)):
            section.grid(row=row, column=0, sticky='ew', pady=(0, 6))
        content.columnconfigure(0, weight=1)

        def arrange(event):
            canvas.itemconfigure(window, width=event.width)
            self.preview_size = max(
                180,
                min(
                    400, event.height - 55, event.width - self.compose_fields.winfo_reqwidth() - 65
                ),
            )
            if self.preview_source is not None:
                self.show_image(self.preview_source)

        def scroll(event):
            if not str(event.widget).startswith(str(canvas)) or isinstance(
                event.widget, ttk.Combobox
            ):
                return
            steps = -1 if event.delta > 0 or event.num == 4 else 1
            canvas.yview_scroll(steps, 'units')
            return 'break'

        content.bind('<Configure>', lambda _: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.bind('<Configure>', arrange)
        for sequence in ('<MouseWheel>', '<Button-4>', '<Button-5>'):
            self.root.bind(sequence, scroll, add='+')

    def _build_treatment_controls(self):
        self.treatment_fields, self.set_treatment_open = self.disclosure(
            self.treatment, 'Adjust treatment', True, inline_column=0
        )
        fields = [
            ('rotate', 'Rotation in degrees (blank = automatic)', ''),
            ('zoom', 'Zoom (0.2 to 5)', '1'),
            ('detail', 'Detail intensity', '1'),
        ]
        for key, label, initial in fields:
            self.field(self.treatment_fields, key, label, initial)
        self.check(self.treatment_fields, 'extend', 'Estender as bordas recortadas', True)
        self.advanced_fields, _ = self.disclosure(self.treatment_fields, 'Advanced settings')
        self.field(self.advanced_fields, 'face', 'Minimum relative face size (0 to 1)', '0.4')
        self.field(
            self.advanced_fields,
            'model',
            'Modelo de recorte',
            'isnet',
            choices=('isnet', 'portrait'),
        )
        import onnxruntime as ort

        self.check(
            self.advanced_fields,
            'cuda',
            'Prefer CUDA for cropping (falls back to CPU)',
            'CUDAExecutionProvider' in ort.get_available_providers(),
        )
        actions = ttk.Frame(self.treatment)
        actions.grid(row=0, column=1, columnspan=2, sticky='w', padx=8)
        treat_button = self.button(actions, 'Treat photo', self.treat)
        treat_button.configure(style='Primary.TButton')
        treat_button.grid_configure(row=0, column=0, columnspan=1)
        self.button(actions, 'Import treated photo', self.import_portrait).grid_configure(
            row=0, column=1, columnspan=1, padx=6
        )
        self.save_portrait_button = self.button(
            actions, 'Save treated portrait…', self.save_portrait
        )
        self.save_portrait_button.grid_configure(row=0, column=2, columnspan=1)
        self.save_portrait_button.state(['disabled'])

    def _build_composition_controls(self):
        self.setting_location = False
        self.field(self.compose_fields, 'site', 'Lunar location', 'Center of the visible face',
                   choices=(*LUNAR_SITES, 'Custom'))
        row = self.compose_fields.grid_size()[1]
        ttk.Label(self.compose_fields, text='Selenographic coordinates (lat, lon)').grid(
            row=row, column=0, sticky='w', padx=(0, 12))
        coords = ttk.Frame(self.compose_fields)
        coords.grid(row=row, column=1, sticky='w')
        self.field(self.compose_fields, 'latitude', 'Lat °', '0', inline=(coords, 0))
        self.field(self.compose_fields, 'longitude', 'Lon °', '0', inline=(coords, 2))
        self.field(self.compose_fields, 'angle', 'Angular width (degrees)', '120')
        self.field(self.compose_fields, 'opacity', 'Photo opacity (%)', '100')
        slider = tk.Scale(
            self.compose_fields,
            from_=0,
            to=100,
            orient='horizontal',
            showvalue=False,
            variable=self.vars['opacity'],
            resolution=1,
        )
        slider.grid(column=1, sticky='ew')
        actions = ttk.Frame(self.compose_fields)
        actions.grid(columnspan=3, sticky='w')
        self.preview_button = self.button(actions, 'Preview', self.compose)
        self.preview_button.configure(style='Primary.TButton')
        self.preview_button.grid_configure(row=0, column=0, columnspan=1)
        self.save_button = self.button(actions, 'Save Moon map…', self.save_image)
        self.save_button.grid_configure(row=0, column=1, columnspan=1, padx=(8, 0))
        self.save_button.state(['disabled'])
        self.preview_size = 320
        self.preview_source = None
        self.preview = ttk.Label(self.composition, anchor='center')
        self.preview.grid(row=0, column=1, sticky='n', padx=6)
        self.preview_note = ttk.Label(self.compose_fields)
        self.preview_note.grid(columnspan=3, sticky='w')

    def _build_mesh_controls(self):
        self.field(self.mesh, 'relief_mode', 'Relief', 'Internal', choices=('Internal', 'External'))
        self.field(self.mesh, 'diam', 'Outer diameter (cm)', '20')
        row = self.mesh.grid_size()[1]
        ttk.Label(self.mesh, text='Wall thickness (mm)').grid(row=row, column=0, sticky='w')
        limits = ttk.Frame(self.mesh)
        limits.grid(row=row, column=1, sticky='w')
        for col, (key, label, value) in enumerate(
            (('thin', 'Minimum', '0.8'), ('thick', 'Maximum', '3.2'))
        ):
            self.field(self.mesh, key, label, value, inline=(limits, col * 2))
        for key, label, initial in [
            ('hole', 'Base opening (mm)', '33.5'),
            ('segments', 'Segments around the equator', '720'),
        ]:
            self.field(self.mesh, key, label, initial)
        self.view_mode = tk.StringVar(value='3D model')
        self.orbit_mesh = None
        self.orbit_key = None
        self.orbit_origin = None
        preview_panel = ttk.Frame(self.mesh)
        preview_panel.grid(
            row=0, column=2, rowspan=self.mesh.grid_size()[1], sticky='n', padx=(12, 0)
        )
        ttk.Label(preview_panel, text='Part preview').pack(anchor='w')
        view = ttk.Combobox(
            preview_panel,
            textvariable=self.view_mode,
            state='readonly',
            values=('3D model', 'Lit simulation', 'External surface'),
        )
        view.pack(fill='x', pady=(1, 4))
        self.view_mode.trace_add('write', lambda *_: self.schedule_print_preview())
        self.mesh_preview = ttk.Label(preview_panel, anchor='center')
        self.mesh_preview.pack()
        self.mesh_preview.bind('<ButtonPress-1>', self.start_orbit)
        self.mesh_preview.bind('<B1-Motion>', self.drag_orbit)
        self.mesh_preview.bind('<MouseWheel>', self.zoom_orbit)
        self.mesh_preview.bind('<Button-4>', self.zoom_orbit)
        self.mesh_preview.bind('<Button-5>', self.zoom_orbit)
        self.orbit_tools = ttk.Frame(preview_panel)
        ttk.Label(self.orbit_tools, text='Arraste para girar · Roda para zoom').pack()
        ttk.Button(self.orbit_tools, text='Return to portrait', command=self.reset_orbit).pack()
        self.export_button = self.button(self.mesh, 'Export STL…', self.stl)
        self.export_button.configure(style='Primary.TButton')
        self.export_button.state(['disabled'])
        self.add_reset_button(self.mesh, 'printing (STL)', (self.mesh,))

    def add_reset_button(self, parent, title, sections):
        button = self.button(
            parent, f'Restore {title} defaults', lambda: self.reset_sections(title, sections)
        )
        button.configure(style='Quiet.TButton')

    def reset_sections(self, title, sections):
        if not messagebox.askyesno(
            f'Restore {title} defaults',
            f'Restore the default values for {title}?',
            parent=self.root,
            default='no',
        ):
            return
        for section in sections:
            for key, initial in self.defaults[section].items():
                if self.vars[key].get() != initial:
                    self.vars[key].set(initial)
        self.status.set(f'Default values restored for {title}.')

    def _build_status_area(self):
        self.status = tk.StringVar(
            value='Check the files. You can treat a photo or compose the Moon with a prepared portrait.'
        )
        footer = ttk.Frame(self.root)
        footer.pack(side='bottom', fill='x')
        self.progress_frame = ttk.Frame(footer)
        self.progress_bar = ttk.Progressbar(self.progress_frame, maximum=100, mode='determinate')
        self.progress_bar.pack(side='left', fill='x', expand=True)
        self.percent = ttk.Label(self.progress_frame, width=5, anchor='e')
        self.percent.pack(side='right')
        ttk.Label(footer, textvariable=self.status, wraplength=680).pack(
            fill='x', padx=16, pady=(0, 10)
        )

    def close(self):
        if self.busy:
            self.status.set('Wait for the current operation to finish before closing the application.')
            return
        try:
            self.session_temp.cleanup()
        except OSError as exc:
            messagebox.showerror('Could not clean temporary files', str(exc), parent=self.root)
            return
        self.cancel_progress_hide()
        self.pool.shutdown(wait=False)
        if self.print_preview_job is not None:
            self.root.after_cancel(self.print_preview_job)
        self.root.destroy()

    def field(self, page, key, label, initial, choices=None, patterns=None, inline=None):
        parent, col = inline or (page, 0)
        row = 0 if inline else parent.grid_size()[1]
        var = self.vars[key] = tk.StringVar(value=initial)
        self.defaults.setdefault(page, {})[key] = initial
        ttk.Label(parent, text=label).grid(
            row=row, column=col, sticky='w', pady=3, padx=(0, 5 if inline else 12)
        )
        widget = (
            ttk.Combobox(
                parent,
                textvariable=var,
                values=choices,
                state='readonly',
                width=max(map(len, choices)) + 1,
            )
            if choices
            else ttk.Entry(parent, textvariable=var, width=5 if inline else 10)
        )
        widget.grid(
            row=row, column=col + 1, sticky='ew' if patterns else 'w', padx=(0, 6 if inline else 0)
        )
        if patterns:

            def browse():
                default_dir = self.photos_dir if key == 'photo' else self.folder / 'assets'
                value = self.pick_file(label, patterns, initial=var.get() or default_dir)
                if value:
                    var.set(str(value))

            ttk.Button(page, text='Browse…', command=browse).grid(row=row, column=2, padx=(6, 0))

    def check(self, page, key, label, initial):
        var = self.vars[key] = tk.BooleanVar(value=initial)
        self.defaults.setdefault(page, {})[key] = initial
        ttk.Checkbutton(page, text=label, variable=var).grid(columnspan=2, sticky='w', pady=2)

    def button(self, page, label, action):
        def invoke():
            try:
                action()
            except Exception as exc:
                messagebox.showerror('Confira os dados', str(exc), parent=self.root)

        button = ttk.Button(page, text=label, command=invoke)
        button.grid(columnspan=3, sticky='w', pady=8)
        return button

    def changed(self, key):
        """Invalida apenas o que depende do controle: peça, composição ou retrato."""
        if self.setting_location:
            return
        if key in ('site', 'latitude', 'longitude'):
            self.setting_location = True
            try:
                if key == 'site':
                    center = LUNAR_SITES.get(self.vars['site'].get())
                    if center is not None:
                        for field, value in zip(('latitude', 'longitude'), center):
                            self.vars[field].set(str(value).replace('.', ','))
                else:
                        self.vars['site'].set('Custom')
            finally:
                self.setting_location = False
        if key in self.defaults[self.mesh]:
            self.schedule_print_preview()
            return
        if key in ('height', 'albedo') and not self.map_paths_ready():
            self.set_maps_open(True)
        # A resolução automática é definida ao tratar. A projeção reutiliza esse PNG
        # mesmo quando o usuário altera a largura angular na composição.
        affects_treatment = (
            key == 'photo'
            or key in self.defaults[self.treatment_fields]
            or key in self.defaults[self.advanced_fields]
        )
        if key == 'photo' or (affects_treatment and self.treated is not None):
            if key != 'photo' and self.treated != self.default_output:
                return  # O retrato importado independe dos ajustes do recorte.
            self.treated = None
            self.has_moon_preview = False
            self.save_portrait_button.state(['disabled'])
            if key == 'photo':
                self.set_treatment_open(True)
            self._invalidate_composition()
            self.show_source_photo()
            return
        self._invalidate_composition()

    def _invalidate_composition(self):
        """Bloqueia as exportações até que a próxima prévia produza mapas atuais."""
        self.maps = None
        self.orbit_mesh = self.orbit_key = None
        self.orbit_tools.pack_forget()
        self.save_button.state(['disabled'])
        self.export_button.state(['disabled'])
        self.mesh_preview.configure(image='', text='')
        self.mesh_preview.image = None
        if self.has_moon_preview:
            self.preview_note.configure(text='Preview out of date', style='Stale.TLabel')
            self.preview_button.configure(text='Update preview')
            self.status.set(
                'Update the preview before saving the map or exporting the STL with the new settings.'
            )

    def show_source_photo(self):
        """Mostra uma miniatura orientada sem guardar a fotografia inteira na interface."""
        path = Path(self.vars['photo'].get())
        self.preview_button.configure(text='Preview')
        try:
            with Image.open(path) as image:
                image.thumbnail((400, 400))
                preview = ImageOps.exif_transpose(image)
        except (OSError, ValueError, Image.DecompressionBombError):
            # O campo também pode conter um caminho incompleto durante a digitação.
            self.preview_source = None
            self.preview.configure(image='')
            self.preview.image = None
            self.preview_note.configure(text='Could not display the photo.' if path.is_file() else '')
            return
        self.show_image(preview)
        self.preview_note.configure(text=f'Original photo · {path.name}', style='TLabel')
        self.status.set('Fotografia selecionada. Clique em Treat photo para preparar o retrato.')

    def schedule_print_preview(self):
        if self.print_preview_job is not None:
            self.root.after_cancel(self.print_preview_job)
        self.export_button.state(['disabled'])
        self.print_preview_job = self.root.after(100, self.refresh_print_preview)

    def reset_orbit(self):
        if self.orbit_mesh is not None:
            self.orbit_lat = self.orbit_lon = 0
            self.orbit_zoom = 1.0
            self.draw_orbit()

    def draw_orbit(self):
        image = self.orbit_mesh.render(self.orbit_lat, self.orbit_lon, self.orbit_zoom)
        picture = ImageTk.PhotoImage(image)
        self.mesh_preview.configure(image=picture, text='')
        self.mesh_preview.image = picture

    def start_orbit(self, event):
        self.orbit_origin = (event.x, event.y)

    def drag_orbit(self, event):
        if self.orbit_mesh is None or self.view_mode.get() != '3D model' or not self.orbit_origin:
            return
        x, y = self.orbit_origin
        self.orbit_lon = (self.orbit_lon + (x - event.x) * .7) % 360
        self.orbit_lat = max(-90, min(90, self.orbit_lat + (event.y - y) * .7))
        self.orbit_origin = (event.x, event.y)
        self.draw_orbit()

    def zoom_orbit(self, event):
        if self.orbit_mesh is not None and self.view_mode.get() == '3D model':
            zoom_in = event.delta > 0 or event.num == 4
            self.orbit_zoom = max(.5, min(4, self.orbit_zoom * (1.2 if zoom_in else 1/1.2)))
            self.draw_orbit()
            return 'break'

    def refresh_print_preview(self):
        self.print_preview_job = None
        if self.maps is None:
            return
        try:
            diameter, opening, thin, thick = (
                self.number(k) for k in ('diam', 'hole', 'thin', 'thick')
            )
            segments = self.number('segments', True)
            external = self.vars['relief_mode'].get() == 'External'
            shell_scale(
                self.maps.maps_for_mesh(external).relief, diameter, thin, thick, opening, segments
            )
        except ValueError:
            self.orbit_mesh = self.orbit_key = None
            self.orbit_tools.pack_forget()
            self.mesh_preview.configure(image='', text='Check the dimensions and mesh resolution.')
            self.export_button.state(['disabled'])
            return
        if self.view_mode.get() == '3D model':
            center = (self.number('latitude'), self.number('longitude'))
            key = (external, diameter, thin, thick, opening, segments, center)
            if self.orbit_key != key:
                first_view = self.orbit_mesh is None
                self.orbit_mesh = MeshPreview.build(self.maps.maps_for_mesh(external), diameter,
                                                   thin, thick, opening, segments, center=center)
                self.orbit_key = key
                if first_view:
                    self.orbit_lat = self.orbit_lon = 0
                    self.orbit_zoom = 1.0
            self.orbit_tools.pack()
            self.draw_orbit()
        else:
            self.orbit_tools.pack_forget()
            image = print_preview(
                self.maps,
                external,
                self.view_mode.get() == 'Lit simulation',
                diameter,
                opening,
                thin,
                thick,
                latitude=self.number('latitude'), longitude=self.number('longitude'),
            )
            picture = ImageTk.PhotoImage(image)
            self.mesh_preview.configure(image=picture, text='')
            self.mesh_preview.image = picture
        if not self.busy:
            self.export_button.state(['!disabled'])

    def number(self, key, integer=False):
        value = float(self.vars[key].get().strip().replace(',', '.'))
        if not math.isfinite(value) or (integer and not value.is_integer()):
            raise ValueError('Check the numeric fields.')
        return int(value) if integer else value

    def path(self, key):
        path = Path(self.vars[key].get())
        if not path.is_file():
            raise ValueError(f'Select a valid file: {path}')
        return path

    def pick_file(self, title, patterns, initial):
        path = Path(initial).expanduser()
        directory = path if path.is_dir() else path.parent
        return filedialog.askopenfilename(
            parent=self.root, title=title, initialdir=str(directory),
            initialfile=path.name if path.is_file() else '',
            filetypes=[('Imagens', tuple(patterns))],
        )

    def destination(self, name):
        suffix = Path(name).suffix
        chosen = filedialog.asksaveasfilename(
            parent=self.root, title='Save as', initialdir=str(self.exports_dir),
            initialfile=name, defaultextension=suffix,
            filetypes=[('Imagem PNG' if suffix == '.png' else 'Malha STL', '*' + suffix)],
        )
        if not chosen:
            return None
        path = Path(chosen)
        if path.suffix.lower() != suffix:
            raise ValueError(f'Use the {suffix} extension to save this file.')
        inputs = [Path(self.vars[k].get()).resolve() for k in ('photo', 'height', 'albedo')]
        if self.treated:
            inputs.append(self.treated.resolve())
        if path.resolve().is_relative_to(Path(self.session_temp.name).resolve()):
            raise ValueError('Choose a destination outside this session temporary directory.')
        if path.resolve() in inputs:
            raise ValueError('Choose an output name different from the input files.')
        return path

    def save_portrait(self):
        if self.treated is None:
            raise ValueError('Treat or import a photo before saving a copy.')
        path = self.destination(f'{self.composition_stem()}_edited.png')
        if path:
            source = self.treated
            self.run(
                'Saving portrait…',
                lambda: atomic_save(path, lambda tmp: self.copy_portrait_png(source, tmp)),
                lambda _: self.status.set(f'Portrait saved em {path}.'),
            )

    def cancel_progress_hide(self):
        if self.progress_hide_job is not None:
            self.root.after_cancel(self.progress_hide_job)
            self.progress_hide_job = None

    def hide_finished_progress(self):
        self.progress_hide_job = None
        self.progress_frame.pack_forget()

    def _disable_processing_controls(self):
        """Guarda os estados originais, inclusive readonly, para restaurá-los após o cálculo."""
        controls = []
        children = list(self.workspace.winfo_children())
        while children:
            widget = children.pop()
            children.extend(widget.winfo_children())
            if isinstance(widget, (ttk.Button, ttk.Entry, ttk.Checkbutton, tk.Scale)):
                if isinstance(widget, ttk.Widget):
                    state = ('disabled' if widget.instate(['disabled']) else
                             'readonly' if widget.instate(['readonly']) else 'normal')
                else:
                    state = widget.cget('state')
                controls.append((widget, state))
                widget.configure(state='disabled')
        return controls

    def _display_pending_progress(self, updates):
        while True:
            try:
                percent, stage = updates.get_nowait()
            except Empty:
                break
            self.progress_bar.configure(value=percent)
            self.percent.configure(text=f'{percent}%')
            self.status.set(stage)

    def run(self, label, work, done, updates=None):
        """Executa o cálculo na thread de trabalho e atualiza widgets apenas na thread do Tk."""
        if self.busy:
            return
        # Validar uma edição pendente antes de guardar os estados dos botões.
        # Caso contrário, salvar o PNG pode restaurar "Exportar STL" desabilitado.
        if self.print_preview_job is not None:
            self.root.after_cancel(self.print_preview_job)
            self.refresh_print_preview()
        self.cancel_progress_hide()
        self.busy = True
        self.status.set(label)
        if updates is None:
            self.progress_frame.pack_forget()
        else:
            self.progress_bar.configure(value=0)
            self.percent.configure(text='0%')
            self.progress_frame.pack(fill='x', padx=16, pady=(0, 8))
        controls = self._disable_processing_controls()
        task = self.pool.submit(work)

        def poll():
            finished = task.done()
            if updates is not None:
                self._display_pending_progress(updates)
            if not finished:
                self.root.after(120, poll)
                return
            self.busy = False
            for widget, state in controls:
                widget.configure(state=state)
            if self.maps is None:
                self.save_button.state(['disabled'])
                self.export_button.state(['disabled'])
            if self.treated is None:
                self.save_portrait_button.state(['disabled'])
            try:
                done(task.result())
                if updates is not None:
                    self.progress_hide_job = self.root.after(1400, self.hide_finished_progress)
            except Exception as exc:
                self.status.set('A etapa falhou. Confira a mensagem e tente novamente.')
                messagebox.showerror('Processing failed', str(exc), parent=self.root)

        self.root.after(120, poll)

    @staticmethod
    def copy_portrait_png(source, target):
        with Image.open(source) as image:
            if image.format != 'PNG':
                ImageOps.exif_transpose(image).convert('RGBA').save(target, format='PNG')
                return
        shutil.copyfile(source, target)  # Preserva alfa e profundidade do PNG original.

    def import_portrait(self):
        chosen = self.pick_file('Import treated photo', IMAGE_PATTERNS, self.photos_dir)
        if chosen:
            self.activate_portrait(Path(chosen), 'Portrait imported')

    def activate_portrait(self, path, label):
        # Valida antes de substituir o retrato e invalidar a composição anterior.
        with Image.open(path) as img:
            if img.format not in ('JPEG', 'PNG', 'BMP', 'WEBP', 'GIF', 'TIFF'):
                raise ValueError('Selecione uma imagem PNG, JPEG, BMP, WebP, GIF ou TIFF.')
            img.thumbnail((320, 320))
            preview = ImageOps.exif_transpose(img)
        self.treated = path
        self.changed('portrait')
        self.save_portrait_button.state(['!disabled'])
        self.set_treatment_open(False)
        self.show_image(preview)
        self.has_moon_preview = False
        self.preview_note.configure(text=f'{label} · {path.name}', style='TLabel')
        self.preview_button.configure(text='Preview')
        self.status.set(f'{label}. Click Preview to inspect the Moon.')

    def treat(self):
        opt = argparse.Namespace(
            foto=self.path('photo'),
            mask=None,
            resolution=None,
            rotate=self.number('rotate') if self.vars['rotate'].get().strip() else None,
            angle=self.number('angle'),
            zoom=self.number('zoom'),
            shift=(0, 0),
            detail=self.number('detail'),
            min_face=self.number('face'),
            no_extend=not self.vars['extend'].get(),
            cuda=self.vars['cuda'].get(),
            model=self.vars['model'].get(),
            force=True,
            preview=None,
        )
        opt.output = self.default_output
        updates = SimpleQueue()

        def done(path):
            self.activate_portrait(path, 'Portrait treated')
            device = ' Recorte processado com CUDA.' if opt.used_cuda else ''
            if opt.used_cpu_fallback:
                device = ' Cropping was processed on the CPU because CUDA was unavailable.'
            self.status.set(
                f'Portrait treated: {path.name}.{device} Click Preview to inspect the Moon.'
            )

        self.run(
            'Reading the photo…',
            lambda: process_portrait(opt, lambda percent, stage: updates.put((percent, stage))),
            done,
            updates,
        )

    def show_image(self, image):
        self.preview_source = image
        scaled = image.copy()
        scaled.thumbnail((self.preview_size, self.preview_size), Image.Resampling.LANCZOS)
        picture = ImageTk.PhotoImage(scaled)
        self.preview.configure(image=picture)
        self.preview.image = picture

    def compose(self):
        photo = self.treated
        angle, opacity = self.number('angle'), self.number('opacity')
        latitude, longitude = self.number('latitude'), self.number('longitude')
        validate_center(latitude, longitude)
        if opacity and (photo is None or not photo.is_file()):
            raise ValueError('Trate a foto ou clique em Import treated photo antes de compor a Lua.')
        height, albedo = self.path('height'), self.path('albedo')
        updates = SimpleQueue()

        def report(percent, stage):
            updates.put((percent, stage))

        def work():
            maps = prepare_moon(height, albedo, photo, angle, opacity, progress=report,
                                latitude=latitude, longitude=longitude)
            report(97, 'Rendering the front preview…')
            return maps, moon_preview(maps.light, maps.relief, latitude, longitude)

        def done(result):
            self.maps, image = result
            self.orbit_mesh = self.orbit_key = None
            self.show_image(image)
            self.has_moon_preview = True
            self.preview_note.configure(text='Preview updated', style='Ready.TLabel')
            self.preview_button.configure(text='Update preview')
            self.save_button.state(['!disabled'])
            self.refresh_print_preview()
            self.workspace.update_idletasks()
            self.scroll_canvas.yview_moveto(
                self.composition.winfo_y() / max(1, self.workspace.winfo_height())
            )
            self.status.set('')
            self.progress_bar.configure(value=100)
            self.percent.configure(text='100%')

        self.run('Reading the height map…', work, done, updates)

    def composition_stem(self):
        """Recupera o nome original quando o tratamento usa o PNG temporário da sessão."""
        if self.treated == self.default_output:
            return Path(self.vars['photo'].get()).stem
        return self.treated.stem if self.treated else 'Lua'

    def save_image(self):
        if self.maps is None:
            raise ValueError('Preview the Moon with the current settings before saving.')
        path = self.destination(f'{self.composition_stem()}_moon.png')
        if not path:
            return
        light = self.maps.light

        def work():
            image = Image.fromarray(np.rint(light * 65535).clip(0, 65535).astype('uint16'))
            atomic_save(path, image.save)

        self.run(
            'Saving the final image…',
            work,
            lambda _: self.status.set(f'Imagem final salva em {path}.'),
        )

    def stl(self):
        if self.maps is None:
            raise ValueError('Preview the Moon with the current settings before exporting the STL.')
        values = [self.number(k) for k in ('diam', 'thin', 'thick', 'hole')]
        segments = self.number('segments', True)
        external = self.vars['relief_mode'].get() == 'External'
        path = self.destination(f'{self.composition_stem()}.stl')
        if path:
            prepared = self.maps
            center = (self.number('latitude'), self.number('longitude'))

            def write_stl(temporary_path):
                write_shell(temporary_path, prepared.maps_for_mesh(external), *values, segments,
                            center=center)

            self.run(
                'Generating the shell and base opening…',
                lambda: atomic_save(path, write_stl),
                lambda _: self.status.set(f'STL saved to {path}. Units: millimeters.'),
            )


# Pontos de entrada · aplicativo e tratamento pela linha de comando


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('foto', type=Path)
    p.add_argument('-o', '--output', type=Path)
    p.add_argument('--model', choices=['portrait', 'isnet'], default='isnet')
    p.add_argument('--cuda', action='store_true')
    p.add_argument('--mask', type=Path)
    p.add_argument('--preview', type=Path)
    p.add_argument('--resolution', type=int)
    p.add_argument('--angle', type=float, default=120)
    p.add_argument('--rotate', type=float)
    p.add_argument('--zoom', type=float, default=1)
    p.add_argument('--shift', type=float, nargs=2, default=(0, 0))
    p.add_argument('--detail', type=float, default=1)
    p.add_argument('--min-face', type=float, default=0.4)
    p.add_argument('--no-extend', action='store_true')
    p.add_argument('--force', action='store_true')
    process_portrait(p.parse_args(argv))


def launch_gui():
    """Inicia a janela depois que o verificador de dependências libera a execução."""
    window = tk.Tk()
    try:
        MoonApp(window)
    except OSError as exc:
        messagebox.showerror('Could not prepare the project', str(exc), parent=window)
        window.destroy()
    else:
        window.mainloop()


if __name__ == '__main__':
    if sys.argv[1:]:
        main()
    else:
        launch_gui()
