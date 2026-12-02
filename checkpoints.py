"""Fail-closed checkpoint loading; do not silently run with random weights."""
from pathlib import Path
import torch

DEFAULT_CHECKPOINT = 'pretrained_models/GynoMRFound/pretrained_GynoMRFound_best.pth'

def read_state(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f'Checkpoint not found: {path}. See README download instructions.')
    obj = torch.load(path, map_location='cpu', weights_only=True)
    for key in ('state_dict', 'model_state_dict', 'model'):
        if isinstance(obj, dict) and isinstance(obj.get(key), dict):
            obj = obj[key]; break
    if not isinstance(obj, dict) or not all(torch.is_tensor(v) for v in obj.values()):
        raise ValueError('Expected a tensor state dictionary')
    result = {}
    for key, value in obj.items():
        while key.startswith('module.'):
            key = key[7:]
        if key in result:
            raise ValueError(f'Duplicate checkpoint key: {key}')
        result[key] = value
    return result

def load_gyno_encoder(model, state, segmentation=False):
    """Transfer only documented shared encoder tensors; retain CLS and head for inference."""
    target = model.state_dict()
    required = {k for k in target if not k.startswith('clip_mlp.')}
    mapped = {}
    for k in required:
        source = 'tokenizer.' + k if segmentation and k.startswith('patch_embedding.') else k
        if source not in state:
            raise RuntimeError(f'Missing required pretrained tensor: {source}')
        if state[source].shape != target[k].shape:
            raise RuntimeError(f'Shape mismatch for {source}: {state[source].shape} vs {target[k].shape}')
        mapped[k] = state[source]
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if set(missing) != set(target) - required or unexpected:
        raise RuntimeError(f'Unexpected transfer result: {missing}, {unexpected}')
    print(f'Loaded {len(mapped)}/{len(required)} required tensors; unused target: {missing}')
    return model
