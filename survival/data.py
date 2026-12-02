"""Explicit patient-level survival data; no implicit folds or basename matching."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

ENDPOINTS = {'os': ('OS',), 'dfs': ('DFS',), 'joint': ('OS', 'DFS')}


def read_table(path):
    path = Path(path)
    if path.suffix.lower() == '.xlsx':
        return pd.read_excel(path, dtype=str, keep_default_na=False)
    if path.suffix.lower() == '.csv':
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    raise ValueError('Expected CSV or XLSX manifest')


def feature_index(path):
    obj = torch.load(path, map_location='cpu', weights_only=True)
    ids, feats = obj['patient_id'], obj['feat']
    if len(ids) != len(feats) or not len(ids):
        raise ValueError('Feature IDs and rows must be nonempty and aligned')
    if 'path' in obj and (len(obj['path']) != len(ids) or len(set(obj['path'])) != len(ids)):
        raise ValueError('Feature paths must be unique and aligned')
    grouped = {}
    for pid, feat in zip(ids, feats):
        if not isinstance(pid, str) or not pid or pid != pid.strip():
            raise ValueError('Feature patient_id must be a nonempty canonical string')
        x = torch.as_tensor(feat).detach().float()
        if x.ndim != 1 or not x.numel() or not torch.isfinite(x).all():
            raise ValueError(f'Invalid feature vector for {pid}')
        grouped.setdefault(pid, []).append(x)
    dims = {x.numel() for bag in grouped.values() for x in bag}
    if len(dims) != 1:
        raise ValueError('Inconsistent embedding dimensions')
    return {pid: torch.stack(bag) for pid, bag in grouped.items()}, dims.pop()


class SurvivalDataset(Dataset):
    def __init__(self, grouped, manifest, endpoint='os', max_feat=20, train=False):
        self.train, self.max_feat = train, max_feat
        self.endpoints = ENDPOINTS[endpoint]
        if max_feat < 1:
            raise ValueError('max_feat must be positive')
        frame = read_table(manifest)
        if 'patient_id' not in frame or frame.empty:
            raise ValueError('Manifest requires patient_id and at least one row')
        ids = frame.patient_id
        if ids.duplicated().any() or any(not x or x != x.strip() for x in ids):
            raise ValueError('Duplicate or noncanonical patient_id')
        self.rows = []
        for row in frame.to_dict('records'):
            pid = row['patient_id']
            if pid not in grouped:
                raise ValueError(f'Missing feature bag for {pid}')
            outcomes = []
            for ep in self.endpoints:
                cols = (f'{ep}_time', f'{ep}_event')
                if ep == 'OS' and endpoint == 'os' and not any(c in frame for c in cols):
                    cols = ('time_days', 'event')
                try:
                    t, e = (float(row[c]) for c in cols)
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f'Missing/invalid {ep} outcome for {pid}') from exc
                if not np.isfinite(t) or t < 0 or e not in (0, 1):
                    raise ValueError(f'Invalid {ep} time/event for {pid}')
                outcomes.append((t, e))
            self.rows.append((pid, grouped[pid], torch.tensor(outcomes, dtype=torch.float64)))

    @property
    def ids(self):
        return {row[0] for row in self.rows}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        pid, x, y = self.rows[index]
        if self.train:
            x = x[torch.randperm(len(x))]
        x = x[:self.max_feat]
        # Retain historical RRTMIL zero-padding convention; no new attention mask.
        x = torch.cat((x, x.new_zeros(self.max_feat-len(x), x.shape[1])))
        return x, y, pid


def check_disjoint(splits):
    seen = set()
    for name, ds in splits.items():
        overlap = seen & ds.ids
        if overlap:
            raise ValueError(f'Patient leakage in {name}: {len(overlap)} overlapping IDs')
        seen |= ds.ids
