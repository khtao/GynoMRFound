import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_data_clinical_task(path):
    data = pd.read_excel(path)
    methods = ['ResNet50 3D Med', 'BrainSegF.', 'PRISM', 'SwinUNETR', 'UNETR', 'RadDiag', 'GynoMRFound']
    res_dict = {}
    for i in range(len(data['Task'])):
        task = data['Task'][i].split('(')[0]
        if task not in res_dict:
            res_dict[task] = {kk: [float(str(data[kk][i]).split('(')[0])] for kk in methods}
        else:
            for kk in methods:
                res_dict[task][kk] += [float(str(data[kk][i]).split('(')[0])]

    res_dict_mean = {}
    for k, v in res_dict.items():
        res_dict_mean[k] = {a: float(np.mean(b)) for a, b in v.items()}
    return res_dict_mean


def load_data_segmentation_task(path):
    data = pd.read_excel(path)
    methods = ['UNet', 'UNETR', 'UNETR Scratch', 'GynoMRFound']
    res_dict = {}
    for i in range(len(data['Task'])):
        task = data['Task'][i].split('(')[0]
        if task not in res_dict:
            res_dict[task] = {kk + '-seg': float(str(data[kk][i]).split('(')[0]) for kk in methods}
    return res_dict


def load_data_report_task(path):
    data = pd.read_excel(path)
    methods = ['ResNet50 3D Med', 'BrainSegF.', 'PRISM', 'SwinUNETR', 'UNETR', 'RadDiag', 'GynoMRFound']
    metrics = ['BLEU1', 'BLEU2', 'BLEU3', 'BLEU4', 'ROUGE_L', 'CIDEr', 'AUC']
    res_dict = {}
    for i in range(len(data['Methods'])):
        method_name = data['Methods'][i].split('(')[0]
        set_name = data['Set'][i]
        if method_name in methods and 'all' in set_name.lower():
            for metric in metrics:
                if metric in data.keys():
                    value = float(str(data[metric][i]).split('(')[0])
                    if method_name not in res_dict.keys():
                        res_dict[method_name] = value
                    else:
                        res_dict[method_name] += value
    return res_dict


data_R2GenGPT = load_data_report_task('R2GenGPT.xlsx')
data_MIL = load_data_report_task('MIL-Report.xlsx')
data_seg = load_data_segmentation_task('Segmentation_Tasks.xlsx')
data_clinical = load_data_clinical_task('Clinical_Tasks.xlsx')
data_clinical['MIL_Report'] = data_MIL
data_clinical['R2GenGPT'] = data_R2GenGPT
data_clinical.update(data_seg)
print(data_clinical.keys())
res_range = {}
for k, v in data_clinical.items():
    all_v = [a for _, a in v.items()]
    local_min = 0.5
    local_max = np.max(all_v)
    res_range[k] = [local_min, local_max, local_max - local_min]

plt.rcParams['xtick.labelsize'] = 8
plt.rcParams['ytick.labelsize'] = 8
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.it'] = 'Arial'
font = {'family': 'Arial',
        'weight': 'medium',
        'size': 8,
        'style': 'normal'}
plt.rc('font', **font)
plt.rcParams['font.sans-serif'] = ['Arial']
width_mm = 120
height_mm = 120
figsize = (width_mm / 25.4, height_mm / 25.4)  # 转换为39.37x31.5英寸[10](@ref)
# 1. 加载并聚合数据
models = ['ResNet50 3D Med', 'BrainSegF.', 'PRISM', 'SwinUNETR', 'UNETR', 'RadDiag', 'GynoMRFound']
models_seg = ['UNet-seg', 'UNETR-seg', 'UNETR Scratch-seg', 'GynoMRFound-seg']

model_colors = {
    'ResNet50 3D Med': '#B3C2D4',  # 浅灰蓝
    'BrainSegF.': '#7A9AAC',  # 中灰蓝
    'PRISM': '#5A7B9A',  # 新增：更深一点的灰蓝色，带一点绿色成分
    'SwinUNETR': '#3A5A75',  # 深蓝
    'UNETR': '#1E3A5F',  # 更深的蓝
    'RadDiag': '#3F4A5E',  # 深红褐
    'GynoMRFound': '#C9184A',  # 鲜艳的红色
    'UNet-seg': '#FFE6C9',
    'UNETR-seg': '#D0A9B0',
    'UNETR Scratch-seg': '#A488A6',
    'GynoMRFound-seg': '#C9184A',  # 鲜艳的红色
}

R_INNER, R_OUTER = 0.25, 1.0
N = len(data_clinical)
task_keys = list(data_clinical.keys())
angles = np.linspace(0, 2 * np.pi, N, endpoint=False)
total_segment_width = (2 * np.pi / N) * 0.85
bar_width = total_segment_width / len(models)
offsets = np.linspace(-total_segment_width / 2 + bar_width / 2, total_segment_width / 2 - bar_width / 2, len(models))

# 任务色带配色
# task_colors = plt.cm.get_cmap('tab20')(np.linspace(0, 1, N)) "#ffbb78",
task_colors = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
    "#393b79", "#637939", "#ffbb78", "#8c6d31", "#843c39", "#7b4173",
    "#5254a3", "#6b4c9a", "#8ca252", "#bd9e39", "#ad494a"
]
fig, ax = plt.subplots(figsize=figsize, subplot_kw={'projection': 'polar'})
task_color_paired = [['DDx-BM', '#dbdb8d'], ['DDx-LM-CS', '#9edae5'],
                     ['DDx-CS-EA-CCC', '#393b79'], ['DDx-LNM', '#17becf'],
                     ['INV-Cervix', '#8c564b'], ['INV-Ovary', '#7f7f7f'], ['INV-Parametrium', '#bcbd22'],
                     ['INV-Myometrium', '#98df8a'],
                     ['INV-Tube', '#c5b0d5'], ['INV-Corpus', '#c49c94'], ['INV-Vagina', '#c7c7c7'],
                     ['STG-FIGO', '#637939'], ['STG-RS', '#9467bd'],
                     ['PathC-HistType', '#f7b6d2'], ['PathC-Grade', '#e377c2'],
                     ['PathC-pStage', '#aec7e8'], ['PathC-LVSI', '#ff9896'],
                     ['BP-ER', '#1f77b4'], ['BP-Ki67', '#ff7f0e'], ['BP-P53', '#2ca02c'], ['BP-PR', '#d62728'],
                     ['OP-NACT', '#ffbb78'], ['OP-OS', '#bd9e39'],
                     ['MIL_Report', '#8ca252'], ['R2GenGPT', '#6b4c9a'],
                     ['ClearTumor', '#7b4173'], ['EndoCancer', '#5254a3'], ['UMD', '#8c6d31'],
                     ['UT-EndoMRI', '#843c39'],
                     ]
# --- 核心绘制 ---
for idx, angle in enumerate(angles):
    task_key, task_color = task_color_paired[idx]
    task_min, task_max, task_range = res_range[task_key]
    # 绘制内圈任务色带 (透明度调大即 alpha 调小)
    ax.bar(angle, 0.04, width=2 * np.pi / N, bottom=1.05, color=task_color, alpha=1, zorder=5)
    ax.bar(angle, 0.04, width=2 * np.pi / N, bottom=R_INNER - 0.03, color=task_color, alpha=1, zorder=5)
    if task_key in data_seg.keys():
        model_keys = models_seg
    else:
        model_keys = models
    # model_keys = data_clinical[task_key].keys()[0]
    print(task_key, task_color, task_min, task_max, model_keys[-1], data_clinical[task_key][model_keys[-1]])
    for i, model in enumerate(model_keys):
        val = data_clinical[task_key][model]
        r_val = R_INNER + (val - task_min) / task_range * (R_OUTER - R_INNER) if task_range > 0 else R_OUTER
        ax.bar(angle + offsets[i], r_val - R_INNER, bottom=R_INNER, width=bar_width * 1.0,
               color=model_colors[model], label=model if idx == 0 else "", zorder=3,
               alpha=1.0 if 'GynoMRFound' in model else 0.8)

        if 'GynoMRFound' in model:
            rot = (angle + offsets[i]) / (2 * np.pi) * 360
            ha_out = 'left'
            ha_in = 'right'
            if 90 < rot < 270:
                rot -= 180
                ha_out = 'right'
                ha_in = 'left'
            if 'seg' in model:
                color = 'green'
            elif 'report' in task_key:
                color = 'red'
            else:
                color = 'black'
            color = 'black'
            ax.text(angle + offsets[i], 1.18, f'{val:0.3f}',
                    fontsize=6, fontweight='bold',
                    ha='center', va='center',
                    rotation=rot,
                    rotation_mode='anchor',
                    color=color)
ax.text(0, 0, f'{0.5:0.3f}',
        fontsize=6, fontweight='bold',
        ha='center', va='center',
        rotation=0,
        rotation_mode='anchor',
        color='black')
# 3. 细节美化与删除角度
ax.set_theta_offset(2 * np.pi)
ax.set_theta_direction(1)
ax.set_xticks([])  # 彻底删掉显示角度
ax.set_xticklabels([])
ax.set_yticklabels([])
ax.yaxis.grid(False)
ax.xaxis.grid(True, color='#F0F0F0', alpha=0.5)
ax.spines['polar'].set_visible(False)
save_path = 'Figure 2(d).png'
plt.savefig(
    save_path,
    dpi=600,  # 高分辨率输出，投稿必备
    bbox_inches='tight',  # 自动计算并裁剪掉多余的白边
    pad_inches=0,  # 设置边距为 0
    transparent=True  # 如果需要透明背景，可设为 True
)
