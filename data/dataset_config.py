import os
from typing import List, Optional, Sequence, Union

from data.mri_dataset import MedLMDBDataset, list_file_tree

DEFAULT_LMDB_ROOT = './data/lmdb/all_datasets_128'
DEFAULT_DATA_ROOT = './data/mri'
DEFAULT_METADATA_DIR = './data/metadata'


def _default(setting: str, fallback: str) -> str:
    return os.environ.get(setting, fallback)


def _meta_files(path: Optional[Union[str, Sequence[str]]]) -> List[str]:
    if path is None:
        path = _default('GYNOMR_METADATA_DIR', DEFAULT_METADATA_DIR)
    if isinstance(path, str):
        if os.path.isdir(path):
            return list_file_tree(path, 'xlsx')
        return [path]
    return list(path)


def _dataset(meta_path, lmdb_root, dir_root, return_key, mode, strict_center, **kwargs):
    return MedLMDBDataset(
        lmdb_root=lmdb_root or _default('GYNOMR_LMDB_ROOT', DEFAULT_LMDB_ROOT),
        dir_root=dir_root or _default('GYNOMR_DATA_ROOT', DEFAULT_DATA_ROOT),
        meta_path=_meta_files(meta_path),
        return_key=return_key,
        contained_nan=True,
        strict_center=strict_center,
        mode=mode,
        **kwargs,
    )


def get_train_class_dataset(meta_path=None, lmdb_root=None, dir_root=None, **kwargs):
    return _dataset(meta_path, lmdb_root, dir_root, 'class', 'train', False, **kwargs)


def get_val_class_dataset(meta_path=None, lmdb_root=None, dir_root=None, **kwargs):
    return _dataset(meta_path, lmdb_root, dir_root, 'class', 'val', True, **kwargs)


def get_train_text_dataset(meta_path=None, lmdb_root=None, dir_root=None, **kwargs):
    return _dataset(meta_path, lmdb_root, dir_root, 'structure', 'train', False, **kwargs)


def get_val_text_dataset(meta_path=None, lmdb_root=None, dir_root=None, **kwargs):
    return _dataset(meta_path, lmdb_root, dir_root, 'structure', 'val', True, **kwargs)


if __name__ == '__main__':
    import json

    print(json.dumps({
        'lmdb_root': _default('GYNOMR_LMDB_ROOT', DEFAULT_LMDB_ROOT),
        'dir_root': _default('GYNOMR_DATA_ROOT', DEFAULT_DATA_ROOT),
        'metadata_dir': _default('GYNOMR_METADATA_DIR', DEFAULT_METADATA_DIR),
    }, indent=2))
