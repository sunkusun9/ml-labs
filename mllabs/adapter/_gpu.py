import os


def _get_cuda_visible_devices():
    env = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    if env is None:
        return None
    if env.strip() in ('', 'NoDevFiles'):
        return []
    return [x.strip() for x in env.split(',')]


def _visible_gpus(gpus, visible):
    if visible is None:
        chosen = gpus
    else:
        by_index = {str(g['physical_id']): g for g in gpus}
        chosen = []
        for token in visible:
            found = by_index.get(token)
            if found is None and token.startswith('GPU-'):
                found = next((g for g in gpus if g['uuid'].startswith(token)), None)
            if found is None:
                # CUDA ignores everything from the first invalid entry on.
                break
            chosen.append(found)
    return [{'cuda_id': cuda_id, 'physical_id': g['physical_id'],
             'free': g['free'], 'total': g['total']}
            for cuda_id, g in enumerate(chosen)]


def _detect_gpus_pynvml(visible):
    import pynvml
    pynvml.nvmlInit()
    try:
        gpus = []
        for phys_id in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(phys_id)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(uuid, bytes):
                uuid = uuid.decode()
            gpus.append({'physical_id': phys_id, 'uuid': uuid, 'free': mem.free, 'total': mem.total})
        return _visible_gpus(gpus, visible)
    finally:
        pynvml.nvmlShutdown()


def _detect_gpus_nvidia_smi(visible):
    import subprocess
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,uuid,memory.free,memory.total', '--format=csv,noheader,nounits'],
            timeout=10
        ).decode()
    except (FileNotFoundError, subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return []

    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 4:
            phys_id, free_mb, total_mb = int(parts[0]), int(parts[2]), int(parts[3])
            gpus.append({'physical_id': phys_id, 'uuid': parts[1],
                         'free': free_mb * 1024 * 1024, 'total': total_mb * 1024 * 1024})

    return _visible_gpus(gpus, visible)


def get_gpus():
    """Returns available GPU info list, respecting CUDA_VISIBLE_DEVICES.

    Each entry: {'cuda_id': int, 'physical_id': int, 'free': int (bytes), 'total': int (bytes)}

    Tries pynvml first, falls back to nvidia-smi. Returns [] if no GPUs available.
    """
    visible = _get_cuda_visible_devices()
    if visible is not None and len(visible) == 0:
        return []

    try:
        return _detect_gpus_pynvml(visible)
    except Exception:
        # Not installed, or installed on a machine without an NVIDIA driver.
        pass

    return _detect_gpus_nvidia_smi(visible)


def get_idle_gpu(min_free_bytes=None):
    """Returns cuda_id of the GPU with the most free memory.

    Args:
        min_free_bytes: Minimum free memory required in bytes. None = no minimum.

    Returns:
        int or None: cuda_id of the selected GPU, or None if no GPU is available.
    """
    gpus = get_gpus()
    if not gpus:
        return None
    if min_free_bytes is not None:
        gpus = [g for g in gpus if g['free'] >= min_free_bytes]
    if not gpus:
        return None
    return max(gpus, key=lambda g: g['free'])['cuda_id']
