# -*- coding: utf-8 -*-
"""
Figure_2-7.py 并行加速版（保留全部原有函数签名与输出格式）

改法一句话：把「1000 次 bootstrap 的 Python 循环」拆成
  1) 能向量化的（均值类：Dice / R2GenGPT / Accuracy）直接改成矩阵运算，不再起进程；
  2) 不能向量化的（AUC / C-index）按「任务单元」用 joblib 多进程并行，
     单元内部串行算自己的 bootstrap，全程只有一层进程池，避免嵌套爆炸。

随机性完全可复现：所有重采样索引仍由 RandomState(42) 按原顺序预先生成，
并行只负责计算，不消耗随机数，因此与原脚本逐轮结果一致（已用合成数据逐项比对）。

用法（环境变量，均可选）：
  FIGURE_N_JOBS             并行进程数，默认 -1 = 用满所有 CPU；设为 1 即退回串行
  FIGURE_N_BOOTSTRAPS       bootstrap 次数，默认 1000
  FIGURE_MIN_PARALLEL_ITEMS 轻量任务启用并行的最小单元数，默认 8
  FIGURE_VERBOSE            是否把汇总表打到 stdout，默认 1

例：
  FIGURE_N_JOBS=8 python Figure_2-7_parallel.py
"""

from __future__ import annotations

import glob
import itertools
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats as scipy_stats
from sklearn.metrics import accuracy_score, roc_auc_score

# ------------------------------------------------------------------ 配置
SEED = 42
N_BOOTSTRAPS = int(os.environ.get("FIGURE_N_BOOTSTRAPS", "1000"))
N_JOBS = int(os.environ.get("FIGURE_N_JOBS", "-1"))
VERBOSE = os.environ.get("FIGURE_VERBOSE", "1") == "1"
# 已向量化的轻量任务，单元数太少时起进程反而更慢；重任务（bootstrap）不受此限制
MIN_PARALLEL_ITEMS = int(os.environ.get("FIGURE_MIN_PARALLEL_ITEMS", "8"))


# ------------------------------------------------- lifelines 缺失时的回退实现
# 优先使用官方 lifelines；仅在未安装时用下面这个等价定义（O(n^2)，内存 O(n)），
# 保证脚本在任意环境都能跑。定义与 lifelines 的 concordance_index 一致：
# 仅比较 t_i < t_j 且事件被观察到的配对，pred 大记 1、相等记 0.5、小记 0。
def _concordance_index_fallback(event_times, predicted_scores, event_observed):
    t = np.asarray(event_times, dtype=float).ravel()
    p = np.asarray(predicted_scores, dtype=float).ravel()
    e = np.asarray(event_observed).ravel().astype(bool)
    total, pairs = 0.0, 0
    for i in range(len(t)):
        if not e[i]:
            continue
        later = t > t[i]
        if not later.any():
            continue
        diff = p[i] - p[later]
        total += np.count_nonzero(diff > 0) + 0.5 * np.count_nonzero(diff == 0)
        pairs += int(later.sum())
    return total / pairs if pairs else 0.5


try:
    from lifelines.utils import concordance_index
except ImportError:  # pragma: no cover
    concordance_index = _concordance_index_fallback

methods_list = ['ResNet50 3D Med', 'BrainSegF.', 'PRISM', 'SwinUNETR', 'UNETR', 'RadDiag', 'OpenMind', 'MAE3D',
                'Joint-training Variant', 'MAE3DCLIP', 'CLIP', 'GynoMRFound-TLI', 'GynoMRFound']
segment_methods_list = ['UNet', 'UNETR', 'UNETR Scratch', 'GynoMRFound']
R2GenGPT_metrics = ['BLEU1', 'BLEU2', 'BLEU3', 'BLEU4', 'ROUGE_L', 'CIDEr', 'Accuracy']


# ------------------------------------------------------------------ 并行底座
def _resolve_jobs(n_jobs=None):
    """把 joblib 风格的 n_jobs 解析成正整数；-1 = 用满 CPU。"""
    if n_jobs is None:
        n_jobs = N_JOBS
    n_jobs = int(n_jobs)
    cpu = os.cpu_count() or 1
    if n_jobs < 0:
        n_jobs = cpu + 1 + n_jobs
    return max(1, min(n_jobs, cpu))


def parallel_map(func, items, n_jobs=None, min_items=None):
    """统一的 map：单核 / 任务太少 / 轻量任务走本地循环，避免被进程开销吃掉。

    min_items 用于区分任务粒度：重计算（每个单元要跑上千次 bootstrap）传 2，
    已向量化的轻量任务用默认的 MIN_PARALLEL_ITEMS。
    """
    items = list(items)
    if not items:
        return []
    jobs = _resolve_jobs(n_jobs)
    # 这些单元内部要跑上千次 bootstrap / AUC，值得起进程；其余已向量化的单元很轻
    heavy = {'_auc_boot_chunk', '_func_boot_chunk', '_cindex_boot_chunk',
             '_clinical_unit', '_mil_chunk', '_key_chunk', '_segment_unit',
             '_pair_unit'}
    if min_items is None:
        min_items = 2 if func.__name__ in heavy else MIN_PARALLEL_ITEMS
    threshold = min_items
    if jobs == 1 or len(items) <= 1 or len(items) < threshold:
        return [func(x) for x in items]
    return Parallel(n_jobs=jobs, prefer="processes", batch_size="auto", verbose=0)(
        delayed(func)(x) for x in items
    )


def _ci_from_scores(scores):
    """保持原脚本的分位数口径：int(0.025*n) / int(0.975*n)。"""
    s = np.sort(np.asarray(scores, dtype=float).ravel())
    if s.size == 0:
        return float('nan'), float('nan')
    return float(s[int(0.025 * s.size)]), float(s[int(0.975 * s.size)])


def _plain_boot_indices(n, n_boot=N_BOOTSTRAPS, seed=SEED):
    """一次性生成 (n_boot, n) 索引矩阵，与原脚本逐轮 randint 的随机序列完全一致。"""
    return np.random.RandomState(seed).randint(0, n, size=(n_boot, n))


def _stratified_boot_indices(y, n_boot=N_BOOTSTRAPS, seed=SEED):
    """按类内 bootstrap，复现原脚本「每轮依次对每个类 choice 一次」的顺序。"""
    rng = np.random.RandomState(seed)
    groups = [np.where(y == c)[0] for c in np.unique(y)]
    out = np.empty((n_boot, len(y)), dtype=np.intp)
    for b in range(n_boot):
        out[b] = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
    return out


def _split_idx(idx, n_chunks):
    n_chunks = max(1, min(n_chunks, len(idx)))
    return np.array_split(idx, n_chunks)


# ------------------------------------------------------------ bootstrap 内核
def _auc_boot_chunk(args):
    """子进程里跑一批 AUC 重采样；类别不全的重采样直接跳过（原脚本会抛错）。"""
    y, p, idx_chunk, multi_class, average = args
    is_1d = p.ndim == 1
    n_cls = 2 if is_1d else p.shape[1]
    out = []
    for ix in idx_chunk:
        yy = y[ix]
        if np.unique(yy).size < n_cls:
            continue
        pp = p[ix] if is_1d else p[ix, :]
        try:
            if is_1d:
                out.append(float(roc_auc_score(yy, pp)))
            else:
                out.append(float(roc_auc_score(yy, pp, multi_class=multi_class, average=average)))
        except ValueError:
            continue
    return out


def bootstrap_auc_ci(y_true, y_pred, n_bootstraps=N_BOOTSTRAPS,
                     multi_class='ovr', average='micro', n_jobs=None):
    y = np.asarray(y_true).ravel()
    p = np.asarray(y_pred, dtype=float)
    idx = _stratified_boot_indices(y, n_bootstraps)
    jobs = _resolve_jobs(n_jobs)
    chunks = [(y, p, c, multi_class, average)
              for c in _split_idx(idx, jobs * 4)]
    parts = parallel_map(_auc_boot_chunk, chunks, n_jobs=jobs)
    scores = np.concatenate(parts) if parts else np.array([])
    return _ci_from_scores(scores)


def _func_boot_chunk(args):
    """通用版：对应原 bootstrap_ci_func（MIL 的 Accuracy 用）。"""
    y, pred, idx_chunk, func = args
    n_cls = np.unique(y).size
    out = []
    for ix in idx_chunk:
        yy = y[ix]
        if np.unique(yy).size < n_cls:
            continue
        try:
            out.append(float(func(yy, pred[ix])))
        except ValueError:
            continue
    return out


def bootstrap_ci_func(y_true, y_pred, func, n_iterations=N_BOOTSTRAPS,
                      alpha=0.95, n_jobs=None):
    y = np.asarray(y_true).ravel()
    pred = np.asarray(y_pred).ravel()
    idx = _stratified_boot_indices(y, n_iterations)
    jobs = _resolve_jobs(n_jobs)
    chunks = [(y, pred, c, func) for c in _split_idx(idx, jobs * 4)]
    parts = parallel_map(_func_boot_chunk, chunks, n_jobs=jobs)
    scores = np.concatenate(parts) if parts else np.array([])
    return _ci_from_scores(scores)


def _cindex_boot_chunk(args):
    """修掉原来的 except: pass —— 那会让 c_index 沿用上一轮的值，静默出错。"""
    times, risk, events, idx_chunk = args
    out = []
    for ix in idx_chunk:
        try:
            out.append(float(concordance_index(times[ix], risk[ix], events[ix])))
        except (ValueError, ZeroDivisionError, IndexError):
            continue
    return out


def bootstrap_cindex_ci(times, risk_scores, events, n_bootstraps=N_BOOTSTRAPS,
                        n_jobs=None):
    times = np.asarray(times, dtype=float)
    risk = np.asarray(risk_scores, dtype=float)
    events = np.asarray(events)
    idx = _plain_boot_indices(len(risk), n_bootstraps)
    jobs = _resolve_jobs(n_jobs)
    chunks = [(times, risk, events, c) for c in _split_idx(idx, jobs * 4)]
    parts = parallel_map(_cindex_boot_chunk, chunks, n_jobs=jobs)
    scores = np.concatenate(parts) if parts else np.array([])
    return _ci_from_scores(scores)


def bootstrap_mean_ci(values, n_bootstraps=N_BOOTSTRAPS, seed=SEED):
    """均值类指标完全向量化：1000 次循环 → 一次矩阵乘法，比并行还快。"""
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        return float('nan'), float('nan'), float('nan')
    idx = _plain_boot_indices(arr.size, n_bootstraps, seed)
    means = np.empty(n_bootstraps, dtype=float)
    # 分块只是为控制峰值内存（1000 x n 的索引矩阵），不影响随机序列
    step = max(1, 2_000_000 // max(1, arr.size))
    for s in range(0, n_bootstraps, step):
        means[s:s + step] = arr[idx[s:s + step]].mean(axis=1)
    lo, hi = _ci_from_scores(means)
    return float(arr.mean()), lo, hi


# ------------------------------------------------------------------ 输出工具
def save_to_excel(data, output_file):
    df = pd.DataFrame(data)
    if '.xlsx' not in str(output_file):
        output_file = str(output_file) + '.xlsx'
    df.to_excel(output_file, index=False)


def _emit(df, save_path=None):
    """并行下逐行 print 会交错，改为最后统一输出一张 CSV 风格汇总表。"""
    if VERBOSE:
        df.to_csv(sys.stdout, index=False)
    if save_path:
        save_to_excel(df, save_path)
    return df


def _pivot(df, index, columns, values='AUC', order=None):
    p = df.pivot(index=index, columns=columns, values=values)
    if order:
        p = p.reindex(columns=[c for c in order if c in p.columns])
    p = p.reset_index()
    p.columns.name = None
    return p


def _aggregate(rows):
    """把 (task, set, method, [值, 下界, 上界]) 按三元组求均值，兼容多 fold / 多 label。"""
    bucket = defaultdict(list)
    for task, st, method, vals in rows:
        bucket[(task, st, method)].append(vals)
    out = []
    for (task, st, method), v in bucket.items():
        m = np.mean(v, axis=0)
        out.append({'Task': task, 'Set': st, 'Method': method,
                    'AUC': f'{m[0]:0.3f}({m[1]:0.3f}-{m[2]:0.3f})'})
    return pd.DataFrame(out)


# ------------------------------------------------------- 解析（只在主进程做）
def _parse_score_cell(cell):
    """原脚本按空格切 "[0.2 0.8]"；这里额外兼容逗号分隔和多余空白。"""
    s = str(cell).strip()[1:-1].replace(',', ' ')
    return np.array([float(a) for a in s.split() if a], dtype=float)


def _parse_auc_units(file_path):
    df = pd.read_excel(file_path, sheet_name=None)
    grouped = {}
    for sheet_name, data in df.items():
        key = sheet_name[:-4] if '(' in sheet_name else sheet_name
        grouped.setdefault(key, {})
        for col in data.columns:
            grouped[key].setdefault(col, {})[sheet_name] = data[col]
    task = os.path.basename(file_path)[:-5]
    units = []
    for sheet_name, data in grouped.items():
        gt = data['Ground Truth']
        gt = gt if isinstance(gt, dict) else {'PP': gt}
        for method in methods_list:
            if method not in data:
                continue
            scores = data[method]
            scores = scores if isinstance(scores, dict) else {'PP': scores}
            for k, v in scores.items():
                label = np.asarray(list(gt[k])).ravel()
                arr = np.array([_parse_score_cell(x) for x in list(v)])
                units.append({'kind': 'auc', 'task': task, 'set': sheet_name,
                              'method': method, 'label': label, 'scores': arr})
    return units


def _parse_cindex_units(file_path):
    df = pd.read_excel(file_path, sheet_name=None)
    task = os.path.basename(file_path)[:-5]
    units = []
    for sheet_name, data in df.items():
        times = np.asarray(data['OS_Time'], dtype=float)
        events = np.asarray(data['OS_Event'])
        for model_name in methods_list:
            if model_name not in data:
                continue
            risk = -np.asarray(data[model_name], dtype=float)
            units.append({'kind': 'cindex', 'task': task, 'set': sheet_name,
                          'method': model_name, 'times': times,
                          'events': events, 'risk': risk})
    return units


# --------------------------------------------------------- 任务单元（可 pickle）
def _clinical_unit(u):
    """一个 (文件 × sheet × 方法 × fold) 单元；bootstrap 在本进程内串行完成。"""
    if u['kind'] == 'auc':
        sa, label = u['scores'], u['label']
        if sa.shape[1] == 2:
            value = float(roc_auc_score(label, sa[:, 1]))
            lo, hi = bootstrap_auc_ci(label, sa[:, 1], n_jobs=1)
        else:
            value = float(roc_auc_score(label, sa, multi_class='ovr', average='micro'))
            lo, hi = bootstrap_auc_ci(label, sa, n_jobs=1)
    else:
        value = float(concordance_index(u['times'], u['risk'], u['events']))
        lo, hi = bootstrap_cindex_ci(u['times'], u['risk'], u['events'], n_jobs=1)
    return (u['task'], u['set'], u['method'], np.array([value, lo, hi], dtype=float))


def _segment_unit(u):
    vals = [bootstrap_mean_ci(a) for a in u['arrays']]
    return (u['task'], 'Internal Test', u['method'], np.mean(vals, axis=0))


def _r2_unit(u):
    return (u['task'], u['set'], u['metric'], np.array(bootstrap_mean_ci(u['scores'])))


def _mil_label(output, target, i):
    """原 cal_MIL_Report_from_json / cal_key_auc_json 里单个语义标签的计算。"""
    output_i = np.array([a[i] for a in output], dtype=float)
    target_i = np.array([a[i] for a in target])
    class_num = sorted(set(target_i.tolist()))
    cls2_dict = {c: j for j, c in enumerate(class_num)}
    output_i = output_i[:, class_num]
    output_i = output_i / output_i.sum(axis=1, keepdims=True)
    target_i = np.array([cls2_dict[a] for a in target_i])

    if target_i.max() > 1:
        auc = float(roc_auc_score(target_i, output_i, average='macro', multi_class='ovo'))
        lo_auc, hi_auc = bootstrap_auc_ci(target_i, output_i, average='macro',
                                          multi_class='ovo', n_jobs=1)
    elif target_i.max() == 1:
        auc = float(roc_auc_score(target_i, output_i[:, 1]))
        lo_auc, hi_auc = bootstrap_auc_ci(target_i, output_i[:, 1], n_jobs=1)
    else:
        auc, lo_auc, hi_auc = 1.0, 1.0, 1.0

    out_label = np.argmax(output_i, axis=1)
    acc = float(accuracy_score(target_i, out_label))
    lo_acc, hi_acc = bootstrap_ci_func(target_i, out_label, accuracy_score, n_jobs=1)
    return (np.array([auc, lo_auc, hi_auc]), np.array([acc, lo_acc, hi_acc]))


def _mil_chunk(task):
    """一次传一份 output/target，处理一批语义标签，减少跨进程拷贝。"""
    method, key, output, target, i_list = task
    return [(method, key, *_mil_label(output, target, i)) for i in i_list]


def _mil_units_from_json(file_path, jobs):
    with open(file_path, 'r') as f:
        res_center = json.load(f)
    method = os.path.basename(file_path)[:-5]
    tasks = []
    for key, data in res_center.items():
        output = [a[0] for a in data]
        target = [a[1] for a in data]
        n_labels = 26
        chunks = [list(r) for r in np.array_split(np.arange(n_labels),
                                                  min(n_labels, jobs * 2))]
        for c in chunks:
            tasks.append((method, key, output, target, c))
    return tasks


def _key_units_from_json(file_path, jobs):
    key_dict = {
        'Cervical Mass': 0, 'Uterine Mass': 1, 'Ovarian Mass': 2, 'Pelvic Mass': 3,
        'Myometrial Invasion': 5, 'Vaginal Invasion': 8,
        'Pelvic Lymphadenopathy': 15, 'Pelvic Free Fluid': 24,
    }
    with open(file_path, 'r') as f:
        res_center = json.load(f)
    method = os.path.basename(file_path)[:-5]
    data = res_center['ALL dataset']
    output = [a[0] for a in data]
    target = [a[1] for a in data]
    tasks = []
    items = list(key_dict.items())
    chunks = [items[i::min(len(items), jobs * 2)]
              for i in range(min(len(items), jobs * 2))]
    for c in chunks:
        tasks.append((method, c, output, target, key_dict))
    return tasks


def _key_chunk(task):
    method, items, output, target, key_dict = task
    rows = []
    for name, i in items:
        auc_vec, _ = _mil_label(output, target, i)
        rows.append((method, name, auc_vec))
    return rows


# ------------------------------------------------------------------ 对外接口
def cal_clinical_metrics(dir_path, save_path=None, n_jobs=None):
    dirs = [dir_path] if not isinstance(dir_path, (list, tuple)) else list(dir_path)
    files = []
    for d in dirs:
        files.extend(sorted(glob.glob(os.path.join(d, '*.xlsx'))))
    files = [p for p in files if '$' not in p]
    units = []
    for pp in files:
        units.extend(_parse_cindex_units(pp) if 'OP-OS' in pp else _parse_auc_units(pp))
    rows = parallel_map(_clinical_unit, units, n_jobs)
    df = _aggregate(rows)
    out = _pivot(df, ['Task', 'Set'], 'Method', order=methods_list) if len(df) else df
    return _emit(out, save_path)


def cal_segment_metrics(dir_path, save_path=None, n_jobs=None):
    jobs = _resolve_jobs(n_jobs)
    files = sorted(glob.glob(os.path.join(dir_path, '*.xlsx')))
    files = [p for p in files if '$' not in p]
    units = []
    for pp in files:
        book = pd.read_excel(pp, sheet_name=None)
        task = os.path.basename(pp)[:-5]
        for model in segment_methods_list:
            if not all(model in d.columns for d in book.values()):
                continue
            units.append({'task': task, 'method': model,
                          'arrays': [np.asarray(d[model], dtype=float) for d in book.values()]})
    rows = parallel_map(_segment_unit, units, n_jobs=jobs)
    df = _aggregate(rows)
    out = _pivot(df, ['Task', 'Set'], 'Method', order=segment_methods_list) if len(df) else df
    return _emit(out, save_path)


def cal_R2GenGPT_metrics(dir_path, save_path=None, n_jobs=None):
    jobs = _resolve_jobs(n_jobs)
    files = sorted(glob.glob(os.path.join(dir_path, '*.xlsx')))
    files = [p for p in files if '$' not in p]
    units = []
    for pp in files:
        book = pd.read_excel(pp, sheet_name=None)
        task = os.path.basename(pp)[:-5]
        for sheet_name, data in book.items():
            for metric in R2GenGPT_metrics:
                if metric in data.columns:
                    units.append({'task': task, 'set': sheet_name, 'metric': metric,
                                  'scores': np.asarray(data[metric], dtype=float)})
    rows = parallel_map(_r2_unit, units, n_jobs=jobs)
    df = pd.DataFrame([{'Methods': t, 'Set': s, 'Metric': m,
                        'AUC': f'{v[0]:0.3f}({v[1]:0.3f}-{v[2]:0.3f})'}
                       for t, s, m, v in rows])
    out = _pivot(df, ['Methods', 'Set'], 'Metric', order=R2GenGPT_metrics) if len(df) else df
    return _emit(out, save_path)


def cal_MIL_Report_metrics(dir_path, save_path=None, n_jobs=None):
    jobs = _resolve_jobs(n_jobs)
    files = sorted(glob.glob(os.path.join(dir_path, '*.json')))
    tasks = []
    for pp in files:
        tasks.extend(_mil_units_from_json(pp, jobs))
    rows = [r for part in parallel_map(_mil_chunk, tasks, n_jobs=jobs) for r in part]
    bucket = defaultdict(lambda: ([], []))
    for method, key, auc_vec, acc_vec in rows:
        bucket[(method, key)][0].append(auc_vec)
        bucket[(method, key)][1].append(acc_vec)
    df = pd.DataFrame([
        {'Methods': method, 'Set': key,
         'AUC': f'{np.mean(a, axis=0)[0]:0.3f}({np.mean(a, axis=0)[1]:0.3f}-{np.mean(a, axis=0)[2]:0.3f})',
         'Accuracy': f'{np.mean(c, axis=0)[0]:0.3f}({np.mean(c, axis=0)[1]:0.3f}-{np.mean(c, axis=0)[2]:0.3f})'}
        for (method, key), (a, c) in bucket.items()
    ])
    return _emit(df, save_path)


def cal_MIL_Report_key_semantics(dir_path, save_path=None, n_jobs=None):
    jobs = _resolve_jobs(n_jobs)
    files = sorted(glob.glob(os.path.join(dir_path, '*.json')))
    tasks = []
    for pp in files:
        tasks.extend(_key_units_from_json(pp, jobs))
    rows = [r for part in parallel_map(_key_chunk, tasks, n_jobs=jobs) for r in part]
    df = pd.DataFrame([{'Methods': m, 'key_semantics': k,
                        'AUC': f'{v[0]:0.3f}({v[1]:0.3f}-{v[2]:0.3f})'}
                       for m, k, v in rows])
    out = _pivot(df, ['Methods'], 'key_semantics') if len(df) else df
    return _emit(out, save_path)


# ------------------------------------------- 兼容旧调用：单文件版仍可 append
def cal_auc_from_xlsx(file_path, results=None, n_jobs=None):
    if results is None:
        results = []
    rows = parallel_map(_clinical_unit, _parse_auc_units(file_path), n_jobs)
    df = _aggregate(rows)
    for rec in df.to_dict('records'):
        results.append(rec)
    return results


def cal_cindex_from_xlsx(file_path, result=None, n_jobs=None):
    if result is None:
        result = []
    rows = parallel_map(_clinical_unit, _parse_cindex_units(file_path), n_jobs)
    for rec in _aggregate(rows).to_dict('records'):
        result.append(rec)
    return result


def cal_dice_from_xlsx(file_path, results=None, n_jobs=None):
    if results is None:
        results = []
    book = pd.read_excel(file_path, sheet_name=None)
    task = os.path.basename(file_path)[:-5]
    units = [{'task': task, 'method': m,
              'arrays': [np.asarray(d[m], dtype=float) for d in book.values()]}
             for m in segment_methods_list if all(m in d.columns for d in book.values())]
    for rec in _aggregate(parallel_map(_segment_unit, units, n_jobs)).to_dict('records'):
        results.append(rec)
    return results


def cal_R2GenGPT_from_xlsx(file_path, results=None, n_jobs=None):
    if results is None:
        results = []
    book = pd.read_excel(file_path, sheet_name=None)
    units = [{'task': os.path.basename(file_path)[:-5], 'set': s, 'metric': m,
              'scores': np.asarray(d[m], dtype=float)}
             for s, d in book.items() for m in R2GenGPT_metrics if m in d.columns]
    for t, s, m, v in parallel_map(_r2_unit, units, n_jobs):
        results.append({'Methods': t, 'Set': s, 'Metric': m,
                        'AUC': f'{v[0]:0.3f}({v[1]:0.3f}-{v[2]:0.3f})'})
    return results


def cal_MIL_Report_from_json(file_path, results=None, n_jobs=None):
    if results is None:
        results = []
    jobs = _resolve_jobs(n_jobs)
    rows = [r for part in parallel_map(_mil_chunk, _mil_units_from_json(file_path, jobs),
                                       n_jobs=jobs) for r in part]
    bucket = defaultdict(lambda: ([], []))
    for method, key, auc_vec, acc_vec in rows:
        bucket[(method, key)][0].append(auc_vec)
        bucket[(method, key)][1].append(acc_vec)
    for (method, key), (a, c) in bucket.items():
        ma, mc = np.mean(a, axis=0), np.mean(c, axis=0)
        results.append({'Methods': method, 'Set': key,
                        'AUC': f'{ma[0]:0.3f}({ma[1]:0.3f}-{ma[2]:0.3f})',
                        'Accuracy': f'{mc[0]:0.3f}({mc[1]:0.3f}-{mc[2]:0.3f})'})
    return results


def cal_key_auc_json(file_path, results=None, n_jobs=None):
    if results is None:
        results = []
    jobs = _resolve_jobs(n_jobs)
    rows = [r for part in parallel_map(_key_chunk, _key_units_from_json(file_path, jobs),
                                       n_jobs=jobs) for r in part]
    for method, key, v in rows:
        results.append({'Methods': method, 'key_semantics': key,
                        'AUC': f'{v[0]:0.3f}({v[1]:0.3f}-{v[2]:0.3f})'})
    return results


# =============================================================================
#                       AUC 配对显著性检验（可配置多种选项）
# =============================================================================
# 「配对」= 同一批样本、同一组 bootstrap 重采样索引同时作用于方法 A / 方法 B，
# 因此 ΔAUC 的方差里天然扣掉了样本间差异，比两个独立 CI 是否重叠严谨得多。
#
# 支持的 6 个维度选项（见 PAIRWISE_OPTIONS 说明与 resolve_config）：
#   test             检验方法：paired_bootstrap / delong / permutation / wilcoxon / t
#   comparisons      对比模式：main_vs_rest / all_pairs / best_vs_rest / 自定义[(A,B)]
#   fold_scope       fold 处理：pool（合并检验）/ per_fold（每个 fold 单独检验）
#   fold_weight      fold 权重：equal（等权，与论文主表 AUC 口径一致）/ size（按样本量）
#   p_method         bootstrap 的 p 值口径：percentile / normal
#   correction       多重比较校正：none / bonferroni / holm / bh，配合 correction_scope
#   output           产出：long / matrix / stars / all
#
# 数据源选项：clinical xlsx（cal_auc_pairwise_significance）
#             MIL json     （cal_mil_auc_pairwise_significance，26 标签或 8 关键语义）
# =============================================================================

PAIRWISE_DEFAULT = {
    'test': 'paired_bootstrap',
    'comparisons': 'main_vs_rest',
    'main_method': 'GynoMRFound',
    'fold_scope': 'pool',
    'fold_weight': 'equal',
    'p_method': 'percentile',
    'correction': 'holm',
    'correction_scope': 'per_set',
    'n_boot': 1000,
    'alpha': 0.05,
    'seed': SEED,
    'multi_class': 'ovr',
    'average': 'micro',
    'output': 'all',
}

PAIRWISE_PRESETS = {
    # 快速试跑：200 次重采样、无校正、只出长表
    'quick': dict(n_boot=200, correction='none', output='long'),
    # 论文主分析：分层配对 bootstrap + Holm 校正 + 全量输出（默认）
    'paper_default': dict(),
    # 参数法交叉验证：DeLong 协方差检验（仅二分类，多分类自动回退配对 bootstrap）
    'delong': dict(test='delong', correction='holm', output='long'),
    # 非参数置换检验：逐样本交换 A/B 分数构造零分布
    'permutation': dict(test='permutation', n_boot=2000, correction='holm', output='long'),
    # 全方法两两比较 + BH-FDR（探索性分析，输出矩阵最直观）
    'all_pairs_fdr': dict(comparisons='all_pairs', correction='bh',
                          correction_scope='global', output='matrix'),
    # 把 fold 当作配对单位：Wilcoxon 符号秩 / 配对 t（fold 数少时统计力低，会标注）
    'per_fold_wilcoxon': dict(test='wilcoxon', fold_scope='pool', output='long'),
    'per_fold_t': dict(test='t', fold_scope='pool', output='long'),
}

PAIRWISE_OPTIONS = {
    'test': ['paired_bootstrap', 'delong', 'permutation', 'wilcoxon', 't'],
    'comparisons': ['main_vs_rest', 'all_pairs', 'best_vs_rest', '自定义 [(A, B), ...]'],
    'fold_scope': ['pool', 'per_fold'],
    'fold_weight': ['equal', 'size'],
    'p_method': ['percentile', 'normal'],
    'correction': ['none', 'bonferroni', 'holm', 'bh'],
    'correction_scope': ['per_set', 'global'],
    'output': ['long', 'matrix', 'stars', 'all'],
    'n_boot': '重采样次数，默认 1000',
    'alpha': '显著性水平，默认 0.05（同时决定星号阈值按 alpha/5、alpha/50 缩放）',
    'main_method': '主方法名，默认 GynoMRFound',
    'seed': '随机种子，默认 42',
    'multi_class/average': 'AUC 口径，默认 ovr/micro；MIL 适配器自动切到 ovo/macro',
}


def resolve_config(preset=None, config=None, **overrides):
    """优先级：默认值 < preset < 环境变量 < config 字典 < 关键字覆盖，并做组合约束检查。"""
    cfg = dict(PAIRWISE_DEFAULT)
    if preset:
        if preset not in PAIRWISE_PRESETS:
            raise ValueError(f'未知 preset={preset!r}，可选：{list(PAIRWISE_PRESETS)}')
        cfg.update(PAIRWISE_PRESETS[preset])
    env = os.environ.get('FIGURE_PAIRWISE_CONFIG')
    if env:
        cfg.update(json.loads(env))
    if config:
        cfg.update(config)
    cfg.update(overrides)

    if cfg['test'] not in PAIRWISE_OPTIONS['test']:
        raise ValueError(f"test 只能是 {PAIRWISE_OPTIONS['test']}")
    if cfg['correction'] not in PAIRWISE_OPTIONS['correction']:
        raise ValueError(f"correction 只能是 {PAIRWISE_OPTIONS['correction']}")
    if cfg['fold_weight'] not in ('equal', 'size'):
        raise ValueError("fold_weight 只能是 equal / size")
    if cfg['output'] not in ('long', 'matrix', 'stars', 'all'):
        raise ValueError("output 只能是 long / matrix / stars / all")
    cfg['n_boot'] = int(cfg['n_boot'])

    notes = []
    if cfg['fold_scope'] == 'per_fold' and cfg['test'] in ('wilcoxon', 't'):
        notes.append('wilcoxon/t 需跨 fold 配对，fold_scope 已自动回退为 pool')
        cfg['fold_scope'] = 'pool'
    if cfg['test'] == 'delong' and cfg['n_boot'] != PAIRWISE_DEFAULT['n_boot']:
        notes.append('delong 不使用 n_boot')
    cfg['notes'] = notes
    return cfg


def _two_sided_p_from_z(z):
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _auc_of(label, scores, multi_class='ovr', average='micro'):
    """与原脚本 / MIL 模块一致的 AUC 口径；单类样本按原 MIL 逻辑记 1.0。"""
    label = np.asarray(label).ravel()
    scores = np.asarray(scores, dtype=float)
    if np.unique(label).size < 2:
        return 1.0
    if scores.ndim == 1:
        return float(roc_auc_score(label, scores))
    if scores.shape[1] == 2:
        return float(roc_auc_score(label, scores[:, 1]))
    return float(roc_auc_score(label, scores, multi_class=multi_class, average=average))


def _fold_map(v):
    """sheet 名带 (1)(2) 时原脚本会存成 dict，否则是裸 Series。"""
    return v if isinstance(v, dict) else {'PP': v}


def _resolve_pairs(methods_present, cfg, quick_auc=None):
    mode = cfg['comparisons']
    if isinstance(mode, (list, tuple)):
        pairs = [tuple(p) for p in mode]
        missing = [p for p in pairs if p[0] not in methods_present or p[1] not in methods_present]
        if missing:
            raise ValueError(f'自定义对比里的方法不存在：{missing}')
        return pairs
    if mode == 'main_vs_rest':
        main = cfg['main_method']
        if main not in methods_present:
            if quick_auc is None:
                raise ValueError(f'主方法 {main!r} 不在该任务里，可换 main_method 或用 best_vs_rest')
            main = max(quick_auc, key=quick_auc.get)
        return [(main, m) for m in methods_present if m != main]
    if mode == 'all_pairs':
        return list(itertools.combinations(methods_present, 2))
    if mode == 'best_vs_rest':
        if quick_auc is None:
            raise ValueError('best_vs_rest 需要 quick_auc')
        best = max(quick_auc, key=quick_auc.get)
        return [(best, m) for m in methods_present if m != best]
    raise ValueError(f'未知 comparisons={mode!r}')


def _parse_auc_pair_tasks(file_path, cfg):
    """把 xlsx 解析成对比单元：每个单元 = (Task, Set, Method_A, Method_B, [fold...])。

    每个 fold 里 label / A 分数 / B 分数三者严格按行对齐，这是配对的前提。
    """
    book = pd.read_excel(file_path, sheet_name=None)
    grouped = {}
    for sheet_name, data in book.items():
        key = sheet_name[:-4] if '(' in sheet_name else sheet_name
        grouped.setdefault(key, {})
        for col in data.columns:
            grouped[key].setdefault(col, {})[sheet_name] = data[col]
    task = os.path.basename(file_path)[:-5]
    tasks = []
    for set_name, cols in grouped.items():
        if 'Ground Truth' not in cols:
            continue
        gt = _fold_map(cols['Ground Truth'])
        present = [m for m in methods_list if m in cols]
        if len(present) < 2:
            continue
        method_folds = {m: _fold_map(cols[m]) for m in present}

        # best_vs_rest 需要先用粗 AUC 排出主方法（不做 bootstrap，开销可忽略）
        quick = None
        if cfg['comparisons'] in ('best_vs_rest', 'main_vs_rest'):
            quick = {}
            for m in present:
                vals = []
                for k in sorted(set(gt) & set(method_folds[m])):
                    label = np.asarray(list(gt[k])).ravel()
                    sa = np.array([_parse_score_cell(x) for x in list(method_folds[m][k])])
                    if len(label) == len(sa):
                        try:
                            vals.append(_auc_of(label, sa, cfg['multi_class'], cfg['average']))
                        except ValueError:
                            pass
                if vals:
                    quick[m] = float(np.mean(vals))

        pairs = _resolve_pairs(present, cfg, quick)
        for a, b in pairs:
            common = sorted(set(gt) & set(method_folds[a]) & set(method_folds[b]))
            folds = []
            for k in common:
                label = np.asarray(list(gt[k])).ravel()
                sa = np.array([_parse_score_cell(x) for x in list(method_folds[a][k])])
                sb = np.array([_parse_score_cell(x) for x in list(method_folds[b][k])])
                if len(label) != len(sa) or len(label) != len(sb) or sa.shape != sb.shape:
                    continue
                folds.append((k, label, sa, sb))
            if not folds:
                continue
            tasks.append({'task': task, 'set': set_name, 'a': a, 'b': b,
                          'folds': folds, 'cfg': cfg, 'source': 'clinical'})
    return tasks


def _mil_prep(output, target, i):
    """与 _mil_label 完全相同的单语义标签预处理（类重排 / 列选择 / 归一化）。"""
    output_i = np.array([a[i] for a in output], dtype=float)
    target_i = np.array([a[i] for a in target])
    class_num = sorted(set(target_i.tolist()))
    cls2_dict = {c: j for j, c in enumerate(class_num)}
    output_i = output_i[:, class_num]
    output_i = output_i / output_i.sum(axis=1, keepdims=True)
    target_i = np.array([cls2_dict[a] for a in target_i])
    return target_i, output_i


KEY_SEMANTIC_INDICES = {
    'Cervical Mass': 0, 'Uterine Mass': 1, 'Ovarian Mass': 2, 'Pelvic Mass': 3,
    'Myometrial Invasion': 5, 'Vaginal Invasion': 8,
    'Pelvic Lymphadenopathy': 15, 'Pelvic Free Fluid': 24,
}


def _parse_mil_pair_tasks(dir_path, cfg, key_semantics=False):
    """MIL json 适配器：每个 json 文件 = 一个方法，26 个语义标签当作「fold」。

    不同方法的样本按索引对齐；要求各 json 的样本顺序一致（原始数据即如此）。
    """
    files = sorted(glob.glob(os.path.join(dir_path, '*.json')))
    if len(files) < 2:
        return []
    centers = {}
    for pp in files:
        with open(pp, 'r') as f:
            centers[os.path.basename(pp)[:-5]] = json.load(f)
    methods_present = [m for m in methods_list if m in centers] or list(centers)
    common_keys = set.intersection(*[set(v) for v in centers.values()])
    indices = (list(KEY_SEMANTIC_INDICES.items()) if key_semantics
               else [(f'label_{i:02d}', i) for i in range(26)])
    tasks = []
    for key in sorted(common_keys):
        n = min(len(centers[m][key]) for m in methods_present)
        outputs = {m: [a[0] for a in centers[m][key][:n]] for m in methods_present}
        targets = {m: [a[1] for a in centers[m][key][:n]] for m in methods_present}
        quick = {}
        for m in methods_present:
            vals = []
            for _, i in indices:
                try:
                    ti, oi = _mil_prep(outputs[m], targets[m], i)
                    vals.append(_auc_of(ti, oi, cfg['multi_class'], cfg['average']))
                except (ValueError, IndexError):
                    pass
            if vals:
                quick[m] = float(np.mean(vals))
        for a, b in _resolve_pairs(methods_present, cfg, quick):
            folds = []
            for name, i in indices:
                try:
                    ta, oa = _mil_prep(outputs[a], targets[a], i)
                    tb, ob = _mil_prep(outputs[b], targets[b], i)
                except (ValueError, IndexError):
                    continue
                if not np.array_equal(ta, tb) or oa.shape != ob.shape:
                    continue
                folds.append((name, ta, oa, ob))
            if folds:
                tasks.append({'task': os.path.basename(dir_path.rstrip('/')),
                              'set': key, 'a': a, 'b': b, 'folds': folds,
                              'cfg': cfg, 'source': 'mil'})
    return tasks


# --------------------------------------------------------------- 检验内核
def _fold_weights(folds, cfg):
    if cfg['fold_weight'] == 'size':
        n = np.array([len(f[1]) for f in folds], dtype=float)
        return n / n.sum()
    return np.ones(len(folds)) / len(folds)


def _obs_stats(folds, cfg):
    aa, bb, dd = [], [], []
    for _, label, sa, sb in folds:
        a = _auc_of(label, sa, cfg['multi_class'], cfg['average'])
        b = _auc_of(label, sb, cfg['multi_class'], cfg['average'])
        aa.append(a)
        bb.append(b)
        dd.append(a - b)
    return np.array(aa), np.array(bb), np.array(dd)


def _pair_bootstrap(folds, w, cfg, delta_obs):
    """分层配对 bootstrap：每个 fold 独立按类重采样，A/B 共用同一组索引。"""
    B = cfg['n_boot']
    idx_f = [_stratified_boot_indices(label, B, seed=cfg['seed'] + 1009 * fi)
             for fi, (_, label, _, _) in enumerate(folds)]
    out = np.full(B, np.nan)
    for b in range(B):
        ds = np.empty(len(folds))
        ok = True
        for fi, (_, label, sa, sb) in enumerate(folds):
            ix = idx_f[fi][b]
            try:
                ds[fi] = (_auc_of(label[ix], sa[ix], cfg['multi_class'], cfg['average'])
                          - _auc_of(label[ix], sb[ix], cfg['multi_class'], cfg['average']))
            except ValueError:
                ok = False
                break
        if ok:
            out[b] = float(np.dot(w, ds))
    valid = out[~np.isnan(out)]
    if valid.size == 0:
        return float('nan'), float('nan'), 1.0, 0, 'bootstrap 无有效重采样'
    lo, hi = _ci_from_scores(valid)
    if cfg['p_method'] == 'normal':
        se = float(valid.std(ddof=1)) if valid.size > 1 else float('nan')
        p = _two_sided_p_from_z(delta_obs / se) if se and se > 0 else 1.0
    else:
        p = 2.0 * min(float(np.mean(valid <= 0)), float(np.mean(valid >= 0)))
        p = float(np.clip(p, 1.0 / valid.size, 1.0))
    return lo, hi, p, int(valid.size), ''


def _delong_fold(label, sa, sb):
    """单 fold 的 DeLong 方差 / 协方差；返回 (Δ, Var(Δ))，不适用时返回 None。"""
    if sa.ndim != 2 or sa.shape[1] != 2 or sb.shape[1] != 2:
        return None
    lab = np.asarray(label).ravel()
    if np.unique(lab).size != 2:
        return None
    y = (lab == np.unique(lab)[1]).astype(int)
    xa, xb = sa[:, 1], sb[:, 1]
    X_a, X_b = xa[y == 1], xb[y == 1]
    Y_a, Y_b = xa[y == 0], xb[y == 0]
    m, n = len(X_a), len(Y_a)
    if m < 2 or n < 2:
        return None

    def components(X, Y):
        theta = (X[:, None] > Y[None, :]).astype(float) + 0.5 * (X[:, None] == Y[None, :])
        auc = float(theta.mean())
        return auc, theta.mean(axis=1) - auc, theta.mean(axis=0) - auc

    auc_a, ra, ca = components(X_a, Y_a)
    auc_b, rb, cb = components(X_b, Y_b)
    v10_a = float(np.dot(ra, ra) / (m - 1))
    v01_a = float(np.dot(ca, ca) / (n - 1))
    v10_b = float(np.dot(rb, rb) / (m - 1))
    v01_b = float(np.dot(cb, cb) / (n - 1))
    v10_ab = float(np.dot(ra, rb) / (m - 1))
    v01_ab = float(np.dot(ca, cb) / (n - 1))
    var = (v10_a + v10_b - 2 * v10_ab) / m + (v01_a + v01_b - 2 * v01_ab) / n
    return auc_a - auc_b, max(var, 0.0)


def _pair_delong(folds, w, cfg, delta_obs):
    ds, vs = [], []
    for _, label, sa, sb in folds:
        r = _delong_fold(label, sa, sb)
        if r is None:
            return None
        ds.append(r[0])
        vs.append(r[1])
    ds, vs = np.array(ds), np.array(vs)
    delta = float(np.dot(w, ds))
    var = float(np.dot(w ** 2, vs))
    if var <= 0:
        return 0.0, 0.0, 1.0, len(folds), 'DeLong 方差为 0（两方法分数相同）'
    se = math.sqrt(var)
    return (delta - 1.96 * se, delta + 1.96 * se,
            _two_sided_p_from_z(delta / se), len(folds), '')


def _pair_permutation(folds, w, cfg, delta_obs):
    """逐样本随机交换 A/B 分数构造 ΔAUC 零分布（双侧置换检验）。"""
    B = cfg['n_boot']
    masks = [np.random.RandomState(cfg['seed'] + 3011 * fi).randint(0, 2, size=(B, len(label)))
             for fi, (_, label, _, _) in enumerate(folds)]
    out = np.full(B, np.nan)
    for b in range(B):
        ds = np.empty(len(folds))
        ok = True
        for fi, (_, label, sa, sb) in enumerate(folds):
            m = masks[fi][b].astype(bool)
            pa = np.where(m[:, None], sb, sa)
            pb = np.where(m[:, None], sa, sb)
            try:
                ds[fi] = (_auc_of(label, pa, cfg['multi_class'], cfg['average'])
                          - _auc_of(label, pb, cfg['multi_class'], cfg['average']))
            except ValueError:
                ok = False
                break
        if ok:
            out[b] = float(np.dot(w, ds))
    valid = out[~np.isnan(out)]
    if valid.size == 0:
        return float('nan'), float('nan'), 1.0, 0, '置换检验无有效轮次'
    p = (1.0 + float(np.sum(np.abs(valid) >= abs(delta_obs)))) / (valid.size + 1)
    lo, hi = _ci_from_scores(valid)  # 此处为零分布区间，不是 Δ 的置信区间
    return lo, hi, p, int(valid.size), 'CI 列为置换零分布区间，非 ΔAUC 置信区间'


def _pair_perfold(folds, w, cfg, delta_obs):
    """把 fold 当作配对单位：Wilcoxon 符号秩 / 单样本 t 检验。"""
    _, _, dd = _obs_stats(folds, cfg)
    F = len(dd)
    if F < 2 or np.allclose(dd, dd[0]):
        return float('nan'), float('nan'), 1.0, F, 'fold 数过少或 Δ 全部相同'
    if cfg['test'] == 'wilcoxon':
        try:
            p = float(scipy_stats.wilcoxon(dd, alternative='two-sided', zero_method='wilcox').pvalue)
        except ValueError:
            p = 1.0
    else:
        p = float(scipy_stats.ttest_1samp(dd, 0.0).pvalue)
    se = float(scipy_stats.sem(dd))
    lo, hi = scipy_stats.t.interval(0.95, F - 1, loc=float(dd.mean()), scale=se)
    note = ''
    if F < 5:
        note = f'仅 {F} 个 fold，跨 fold 检验统计力很低，仅供参考'
    return float(lo), float(hi), p, F, note


def _run_pair_test(folds, cfg):
    """返回 (auc_a, auc_b, delta, ci_lo, ci_hi, p, n_eff, test_used, note)。"""
    w = _fold_weights(folds, cfg)
    aa, bb, dd = _obs_stats(folds, cfg)
    auc_a, auc_b = float(np.dot(w, aa)), float(np.dot(w, bb))
    delta = float(np.dot(w, dd))
    test, note = cfg['test'], ''
    result = None
    if test == 'delong':
        result = _pair_delong(folds, w, cfg, delta)
        if result is None:
            note = '存在多分类/单类 fold，DeLong 不适用，已回退 paired_bootstrap'
            test = 'paired_bootstrap(fallback)'
            result = _pair_bootstrap(folds, w, cfg, delta)
    elif test == 'paired_bootstrap':
        result = _pair_bootstrap(folds, w, cfg, delta)
    elif test == 'permutation':
        result = _pair_permutation(folds, w, cfg, delta)
    elif test in ('wilcoxon', 't'):
        result = _pair_perfold(folds, w, cfg, delta)
    lo, hi, p, n_eff, note2 = result
    return auc_a, auc_b, delta, lo, hi, p, n_eff, test, '; '.join(x for x in (note, note2) if x)


def _pair_unit(unit):
    """一个对比单元 → 1 行（pool）或 F 行（per_fold）。可 pickle，供多进程调用。"""
    cfg = unit['cfg']
    folds, a, b = unit['folds'], unit['a'], unit['b']
    base = {'Task': unit['task'], 'Set': unit['set'], 'Method_A': a, 'Method_B': b,
            'Source': unit['source']}
    rows = []
    if cfg['fold_scope'] == 'per_fold':
        for name, label, sa, sb in folds:
            one = [(name, label, sa, sb)]
            aa, bb, dl, lo, hi, p, n_eff, used, note = _run_pair_test(one, cfg)
            rows.append({**base, 'Fold': name, 'N': len(label),
                         'AUC_A': round(aa, 4), 'AUC_B': round(bb, 4),
                         'DeltaAUC': round(dl, 4), 'CI_low': round(lo, 4),
                         'CI_high': round(hi, 4), 'p_raw': p,
                         'n_eff': n_eff, 'test_used': used, 'note': note})
    else:
        aa, bb, dl, lo, hi, p, n_eff, used, note = _run_pair_test(folds, cfg)
        rows.append({**base, 'Fold': 'ALL', 'N': int(sum(len(f[1]) for f in folds)),
                     'AUC_A': round(aa, 4), 'AUC_B': round(bb, 4),
                     'DeltaAUC': round(dl, 4), 'CI_low': round(lo, 4),
                     'CI_high': round(hi, 4), 'p_raw': p,
                     'n_eff': n_eff, 'test_used': used, 'note': note})
    return rows


# ------------------------------------------------------- 多重比较校正与输出
def _adjust_pvalues(p, method):
    p = np.asarray(p, dtype=float)
    m = p.size
    if m == 0 or method == 'none':
        return p.copy()
    if method == 'bonferroni':
        return np.minimum(1.0, p * m)
    order = np.argsort(p)
    ranked = p[order]
    if method == 'holm':
        adj = np.maximum.accumulate((m - np.arange(m)) * ranked)
    elif method == 'bh':
        adj = np.minimum.accumulate((m / np.arange(1, m + 1) * ranked)[::-1])[::-1]
    else:
        raise ValueError(method)
    out = np.empty(m)
    out[order] = np.minimum(1.0, adj)
    return out


def _stars(p, alpha=0.05):
    if not np.isfinite(p):
        return 'na'
    if p >= alpha:
        return 'ns'
    if p < alpha / 50:
        return '***'
    if p < alpha / 5:
        return '**'
    return '*'


def _apply_correction(df, cfg):
    if df.empty:
        df['p_adj'] = []
        df['sig'] = []
        return df
    keys = ['Task', 'Set'] if cfg['correction_scope'] == 'per_set' else None
    padj = np.empty(len(df))
    if keys is None:
        padj[:] = _adjust_pvalues(df['p_raw'].values, cfg['correction'])
    else:
        for _, idx in df.groupby(keys, sort=False).groups.items():
            pos = df.index.get_indexer(idx)
            padj[pos] = _adjust_pvalues(df.loc[idx, 'p_raw'].values, cfg['correction'])
    df = df.copy()
    df['p_adj'] = padj
    df['sig'] = [_stars(p, cfg['alpha']) for p in padj]
    return df


def _pair_matrices(df, value):
    blocks = []
    for (task, st), g in df.groupby(['Task', 'Set'], sort=False):
        p = g.pivot_table(index='Method_A', columns='Method_B', values=value, aggfunc='first')
        p.insert(0, 'Set', st)
        p.insert(0, 'Task', task)
        blocks.append(p.reset_index().rename_axis(None, axis=1))
    return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()


def _pair_stars_table(df):
    """把 ΔAUC + 显著性星号贴回「主方法 vs 各对照」的紧凑表。"""
    blocks = []
    for (task, st, a), g in df.groupby(['Task', 'Set', 'Method_A'], sort=False):
        row = {'Task': task, 'Set': st, 'Method_A': a,
               'AUC_A': g['AUC_A'].iloc[0], 'N': g['N'].iloc[0],
               'correction': g.get('correction_used', pd.Series([''])).iloc[0]
               if 'correction_used' in g else ''}
        for _, r in g.iterrows():
            row[f"vs {r['Method_B']}"] = f"{r['DeltaAUC']:+.3f} {r['sig']} (p={r['p_adj']:.3g})"
        blocks.append(row)
    return pd.DataFrame(blocks)


def _write_pairwise_excel(sheets, save_path):
    if not save_path:
        return
    path = str(save_path) + ('' if '.xlsx' in str(save_path) else '.xlsx')
    with pd.ExcelWriter(path, engine='openpyxl') as w:
        for name, df in sheets.items():
            (df if len(df) else pd.DataFrame({'info': ['无结果']})).to_excel(
                w, sheet_name=str(name)[:31], index=False)


def run_pairwise_significance(tasks, config=None, preset=None, save_path=None,
                              n_jobs=None, **overrides):
    """通用入口：传入对比单元列表，返回 {'long', 'p_matrix', 'delta_matrix', 'stars'}。"""
    cfg = resolve_config(preset=preset, config=config, **overrides)
    if not tasks:
        if VERBOSE:
            print('[pairwise] 没有可配对的 AUC 任务（需要同一任务里至少 2 个方法）')
        return {'long': pd.DataFrame()}
    for t in tasks:
        t['cfg'] = cfg
    parts = parallel_map(_pair_unit, tasks, n_jobs=n_jobs)
    long_df = pd.DataFrame([r for part in parts for r in part])
    long_df = long_df.reset_index(drop=True)
    long_df['correction_used'] = (f"{cfg['correction']}@{cfg['correction_scope']}"
                                  if cfg['correction'] != 'none' else 'none')
    long_df = _apply_correction(long_df, cfg)
    cols = ['Task', 'Set', 'Fold', 'Method_A', 'Method_B', 'Source', 'N',
            'AUC_A', 'AUC_B', 'DeltaAUC', 'CI_low', 'CI_high',
            'p_raw', 'p_adj', 'sig', 'n_eff', 'test_used',
            'correction_used', 'note']
    long_df = long_df[[c for c in cols if c in long_df.columns]]

    out = {'long': long_df}
    want = cfg['output']
    if want in ('matrix', 'all'):
        out['p_matrix'] = _pair_matrices(long_df, 'p_adj')
        out['delta_matrix'] = _pair_matrices(long_df, 'DeltaAUC')
    if want in ('stars', 'all'):
        out['stars'] = _pair_stars_table(long_df)
    if want == 'long':
        out = {'long': long_df}

    if VERBOSE:
        print(f"[pairwise] test={cfg['test']} comparisons={cfg['comparisons']} "
              f"correction={cfg['correction']}@{cfg['correction_scope']} "
              f"pairs={len(long_df)}")
        for n in cfg['notes']:
            print('[pairwise] ' + n)
        print(long_df.to_string(index=False, max_rows=40))
    _write_pairwise_excel(out, save_path)
    return out


def cal_auc_pairwise_significance(dir_path, save_path=None, config=None,
                                  preset=None, n_jobs=None, **overrides):
    """临床 xlsx（AUC 任务）的配对显著性；自动跳过 OP-OS 生存任务与 $ 临时文件。"""
    cfg = resolve_config(preset=preset, config=config, **overrides)
    dirs = [dir_path] if not isinstance(dir_path, (list, tuple)) else list(dir_path)
    files = []
    for d in dirs:
        files.extend(sorted(glob.glob(os.path.join(d, '*.xlsx'))))
    files = [p for p in files if '$' not in p and 'OP-OS' not in p]
    tasks = []
    for pp in files:
        tasks.extend(_parse_auc_pair_tasks(pp, cfg))
    return run_pairwise_significance(tasks, config=cfg, save_path=save_path,
                                     n_jobs=n_jobs)


def cal_mil_auc_pairwise_significance(dir_path, save_path=None, config=None,
                                      preset=None, key_semantics=False,
                                      n_jobs=None, **overrides):
    """MIL json 的配对显著性：每个语义标签视作一个 fold。

    默认 AUC 口径与原 MIL 模块一致（ovo/macro）；key_semantics=True 时只检验 8 个关键语义。
    """
    cfg = resolve_config(preset=preset, config=config, **overrides)
    explicit = dict(config or {})
    explicit.update(overrides)
    # 原 MIL 模块的多分类口径是 ovo/macro，用户显式指定时以用户为准
    if 'multi_class' not in explicit:
        cfg['multi_class'] = 'ovo'
    if 'average' not in explicit:
        cfg['average'] = 'macro'
    tasks = _parse_mil_pair_tasks(dir_path, cfg, key_semantics=key_semantics)
    return run_pairwise_significance(tasks, config=cfg, save_path=save_path,
                                     n_jobs=n_jobs)


if __name__ == '__main__':
    # 输出文件统一在外层写一次，避免原脚本「每个 xlsx 都覆盖同一个文件」+ 并行写竞争
    # cal_clinical_metrics(['Clinical_Tasks_ADD', 'Clinical_Tasks'], save_path='Clinical_Tasks')
    # cal_segment_metrics('Segmentation_Tasks', save_path='Segmentation_Tasks')
    # cal_R2GenGPT_metrics('R2GenGPT', save_path='R2GenGPT_metrics')
    # cal_MIL_Report_metrics('R2GenGPT', save_path='MIL_Report_metrics')
    # cal_MIL_Report_key_semantics('MIL-Report', save_path='MIL_Report_key_semantics')

    # ---- AUC 配对显著性（FIGURE_PAIRWISE_PRESET 可切换预设）----

    pair_preset='all_pairs_fdr'
    cal_auc_pairwise_significance(
            ['Clinical_Tasks_ADD', 'Clinical_Tasks'],
            save_path='Clinical_Tasks_pairwise', preset=pair_preset)
    data = pd.read_excel('Clinical_Tasks_pairwise.xlsx')
    num = 0
    for ns in data['sig']:
        if ns != 'ns':
            num += 1
    print(pair_preset, '*', num)
