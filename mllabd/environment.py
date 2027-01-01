import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version

from mllabs._executor import _available_cores

PACKAGES = ('ml-labs', 'numpy', 'pandas', 'polars', 'scikit-learn', 'lightgbm', 'xgboost',
            'catboost', 'tensorflow', 'torch', 'shap', 'imbalanced-learn', 'optuna')
GPU_FIELDS = ('index', 'name', 'memory.total', 'memory.used', 'utilization.gpu')


def _memory():
    try:
        with open('/proc/meminfo', encoding='ascii') as f:
            found = dict(line.split(':', 1) for line in f)
        total, free = (int(found[k].split()[0]) / 1024 ** 2 for k in ('MemTotal', 'MemAvailable'))
    except (OSError, KeyError, ValueError):
        return None
    return {'total_gb': round(total, 1), 'available_gb': round(free, 1)}


def _number(text):
    return int(text) if text.isdigit() else None


def _gpus():
    try:
        done = subprocess.run(
            ['nvidia-smi', f"--query-gpu={','.join(GPU_FIELDS)}", '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in done.stdout.splitlines():
        cells = [c.strip() for c in line.split(',')]
        if len(cells) == len(GPU_FIELDS):
            index, name, total, used, busy = cells
            gpus.append({'id': _number(index), 'name': name, 'memory_mb': _number(total),
                         'used_mb': _number(used), 'busy_percent': _number(busy)})
    return gpus


def _packages():
    found = {}
    for name in PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


def environment():
    return {'system': platform.platform(), 'python': platform.python_version(),
            'cpu': {'threads': _available_cores(), 'machine_threads': os.cpu_count()},
            'memory': _memory(), 'gpus': _gpus(), 'packages': _packages()}
