"""Shared code for the pneumonia project.

Training (Build and train model.ipynb) and inference (Inference.ipynb) both import
the image preprocessing from here, so the two paths cannot drift apart.

Written to run on Python 3.6+ and older library versions found in course workspaces.
"""
import json
import os
import threading
import time
from glob import glob

import numpy as np
import pandas as pd
from PIL import Image

IMG_SIZE = 224

DISEASES = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion',
    'Emphysema', 'Fibrosis', 'Hernia', 'Infiltration', 'Mass', 'Nodule',
    'Pleural_Thickening', 'Pneumonia', 'Pneumothorax',
]

# Ages above this are treated as metadata errors.
MAX_PLAUSIBLE_AGE = 100


# ---------------------------------------------------------------------------
# Paths and metadata
# ---------------------------------------------------------------------------
def data_dir():
    """Root of the NIH data. Override with the NIH_DATA_DIR environment variable."""
    return os.environ.get('NIH_DATA_DIR', '/data')


def find_image_paths(root=None):
    root = root or data_dir()
    paths = glob(os.path.join(root, 'images*', '*', '*.png'))
    if not paths:
        paths = glob(os.path.join(root, 'images*', '*.png'))
    return {os.path.basename(p): p for p in paths}


def parse_age(value):
    """Convert 58, '58', '058Y', '011M' or '005D' to years."""
    if pd.isnull(value):
        return np.nan
    text = str(value).strip().upper()
    divisor = {'Y': 1.0, 'M': 12.0, 'W': 52.0, 'D': 365.0}
    try:
        if text and text[-1] in divisor:
            return float(text[:-1]) / divisor[text[-1]]
        return float(text)
    except ValueError:
        return np.nan


def add_label_columns(df):
    """Add one 0/1 column per disease using exact token matching on 'Finding Labels'."""
    df = df.copy()
    tokens = df['Finding Labels'].fillna('').map(lambda s: set(s.split('|')))
    for disease in DISEASES:
        df[disease] = tokens.map(lambda t, d=disease: int(d in t))
    df['No Finding'] = tokens.map(lambda t: int('No Finding' in t))
    df['n_findings'] = df[DISEASES].sum(axis=1)
    df['pneumonia_class'] = df['Pneumonia']
    return df


def load_metadata(csv_path):
    df = pd.read_csv(csv_path)
    df = df[[c for c in df.columns if not str(c).startswith('Unnamed')]]
    df['age_years'] = df['Patient Age'].map(parse_age)
    return add_label_columns(df)


# ---------------------------------------------------------------------------
# Image preprocessing (shared by training and inference)
# ---------------------------------------------------------------------------
def resize_gray(image, size=IMG_SIZE):
    """PIL image or 2-D uint8 array -> (size, size) uint8 grayscale, bilinear."""
    if isinstance(image, np.ndarray):
        if image.ndim != 2 or image.dtype != np.uint8:
            raise ValueError('expected a 2-D uint8 array')
        image = Image.fromarray(image)
    image = image.convert('L')
    if image.size != (size, size):
        image = image.resize((size, size), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8)


def load_png(path, size=IMG_SIZE):
    with Image.open(path) as handle:
        return resize_gray(handle, size)


def load_png_batch(paths, size=IMG_SIZE, workers=8):
    """Load many PNGs into an (N, size, size) uint8 array using threads."""
    from concurrent.futures import ThreadPoolExecutor
    paths = list(paths)
    out = np.zeros((len(paths), size, size), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, arr in enumerate(pool.map(lambda p: load_png(p, size), paths)):
            out[i] = arr
            if (i + 1) % 2000 == 0:
                print('  loaded {} / {}'.format(i + 1, len(paths)))
    return out


def to_model_input(gray_batch, mean, std):
    """(N, H, W) or (N, H, W, 1) values in 0-255 -> (N, H, W, 3) float32.

    x = (pixel / 255 - mean) / std, then the grayscale channel is repeated three
    times because the ImageNet-pretrained backbone expects three channels.
    `mean` and `std` are scalars computed on the TRAINING images only.
    """
    x = np.asarray(gray_batch, dtype=np.float32)
    if x.ndim == 4:
        x = x[..., 0]
    x = (x / 255.0 - mean) / std
    return np.repeat(x[..., None], 3, axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Memory log (written to disk as it goes, so it survives a workspace restart)
# ---------------------------------------------------------------------------
_MEMORY = {'path': None}


def _read(path):
    try:
        with open(path) as handle:
            return handle.read()
    except (IOError, OSError):
        return ''


def memory_status():
    """Memory of this process and of the container, in GB (Linux; 'n/a' elsewhere)."""
    def gb(text, scale=1.0):
        return '{:.2f}'.format(float(text) * scale / 2 ** 30) if text.strip().isdigit() else 'n/a'
    fields = dict(line.split(':', 1) for line in _read('/proc/self/status').splitlines() if ':' in line)
    process = gb(fields.get('VmRSS', '').replace('kB', ''), 1024)
    base = '/sys/fs/cgroup/'
    used = _read(base + 'memory.current') or _read(base + 'memory/memory.usage_in_bytes')
    limit = _read(base + 'memory.max') or _read(base + 'memory/memory.limit_in_bytes')
    stat = dict(line.split()[:2] for line in
                (_read(base + 'memory.stat') or _read(base + 'memory/memory.stat')).splitlines())
    anon = stat.get('anon') or stat.get('total_rss') or ''
    return 'process {} | container used {} (not file cache {}) of limit {} GB'.format(
        process, gb(used), gb(anon), gb(limit))


def log_memory(note=''):
    if _MEMORY['path']:
        try:
            with open(_MEMORY['path'], 'a') as handle:
                handle.write('{} | {} | {}\n'.format(time.strftime('%H:%M:%S'), memory_status(), note))
                handle.flush()
                os.fsync(handle.fileno())
        except (IOError, OSError):
            pass


def start_memory_log(path, seconds=5):
    """Append a memory reading to `path` every few seconds from a background thread."""
    first = _MEMORY['path'] is None
    _MEMORY['path'] = path
    log_memory('--- new run ---')
    if first:
        def loop():
            while True:
                time.sleep(seconds)
                log_memory()
        threading.Thread(target=loop, daemon=True).start()


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def save_json(obj, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, 'w') as handle:
        json.dump(_plain(obj), handle, indent=2)


def load_json(path):
    with open(path) as handle:
        return json.load(handle)


def save_figure(fig, name, folder=os.path.join('outputs', 'figures')):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, name + '.png'), dpi=110, bbox_inches='tight')
