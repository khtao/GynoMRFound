import pandas as pd
import matplotlib.ticker as ticker
from lifelines import CoxPHFitter
from matplotlib.lines import Line2D
import datetime
from datetime import timezone
if not hasattr(datetime, 'UTC'):
    datetime.UTC = timezone.utc
import numpy as np
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import matplotlib.pyplot as plt
from lifelines.plotting import add_at_risk_counts
def km_analysis(pred_scores, survival_time, survival_event, output_file, analysis_type, median_score=None,
                show_ci=True,test=False):
    """
        Kaplan-Meier生存分析，并根据需求修改图形。
        - pred_scores：预测的风险评分（数组或Tensor）
        - survival_time：生存时间（数组或Tensor）
        - survival_event：事件发生标记（1表示事件发生，0表示删失）（数组或Tensor）
        - output_dir：保存结果的输出目录
        - analysis_type：分析类型（例如训练集、验证集等），用于命名输出文件
        - median_score：用于分组的风险评分中位数（默认为None，自动计算）
        - show_ci：是否显示置信区间（默认为False）
        """
    if median_score is None:
        median_score = np.median(pred_scores)
    # if torch.is_tensor(pred_scores):
    #     pred_scores = pred_scores.detach().cpu().numpy()
    # if torch.is_tensor(survival_time):
    #     survival_time = survival_time.detach().cpu().numpy()
    # if torch.is_tensor(survival_event):
    #     survival_event = survival_event.detach().cpu().numpy()
    high_risk_group = pred_scores >= median_score
    low_risk_group = pred_scores < median_score
    low_risk_survival_time = survival_time[low_risk_group]
    low_risk_survival_event = survival_event[low_risk_group]
    high_risk_survival_time = survival_time[high_risk_group]
    high_risk_survival_event = survival_event[high_risk_group]
    kmf_low = KaplanMeierFitter()
    kmf_high = KaplanMeierFitter()
    plt.style.use('classic')
    fig, ax = plt.subplots(figsize=(20, 16))
    kmf_high.fit(high_risk_survival_time, event_observed=high_risk_survival_event, label="High Risk")
    kmf_high.plot(ax=ax, ci_show=show_ci, lw=2, color="red", marker="|")
    for t, row in kmf_high.event_table.iterrows():
        if row['censored'] > 0:
            ax.plot(t, kmf_high.predict(t), marker="|", markersize=8, color="red")
    kmf_low.fit(low_risk_survival_time, event_observed=low_risk_survival_event, label="Low Risk")
    kmf_low.plot(ax=ax, ci_show=show_ci, lw=2, color="blue", marker="|")
    for t, row in kmf_low.event_table.iterrows():
        if row['censored'] > 0:
            ax.plot(t, kmf_low.predict(t), marker="|", markersize=8, color="blue")
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    if analysis_type.upper() == "OS":
        y_label = "Overall survival (%)"
    elif analysis_type.upper() == "DFS":
        y_label = "Disease-free survival (%)"
    else:
        y_label = "Survival (%)"
    ax.set_xlabel("Time (days)", fontsize=28, color="black")

    ax.set_ylabel(y_label, fontsize=28, color="black")

    ax.set_title(f"Kaplan-Meier Survival Curves ({analysis_type}): High Risk vs Low Risk", fontsize=24,y=1.05)
    ax.set_xlim(-100, 4500)
    ax.set_xticks(range(0, 4501, 500))

    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%d'))
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", labelsize=28)
    ax.tick_params(axis='y', which='both', right=False)
    add_at_risk_counts(kmf_low, kmf_high, ax=ax, fontsize=26, ypos=-0.9)
    plt.subplots_adjust(bottom=0.3)
    results = logrank_test(low_risk_survival_time, high_risk_survival_time,
                           event_observed_A=low_risk_survival_event,
                           event_observed_B=high_risk_survival_event)
    p_value = results.p_value
    df_cox = pd.DataFrame({
        'T': survival_time,
        'E': survival_event,
        'group': (pred_scores >= median_score).astype(int)
    })
    cph = CoxPHFitter(penalizer=0.2)
    cph.fit(df_cox, duration_col='T', event_col='E')
    hr = cph.summary.loc['group', 'exp(coef)']
    ci_lower = cph.summary.loc['group', 'exp(coef) lower 95%']
    ci_upper = cph.summary.loc['group', 'exp(coef) upper 95%']
    if p_value < 0.001:
        p_value_text = '<0.001'
    else:
        p_value_text = f'={p_value:.3f}'

    labels = []
    handles = []
    labels.extend([
        f'Log-rank p{p_value_text}',
        f'HR: {hr:.2f} (95% CI: {ci_lower:.2f}-{ci_upper:.2f})'
    ])
    blank_handle = Line2D([], [], linestyle='none')
    handles.extend([blank_handle, blank_handle])
    handle, label = ax.get_legend_handles_labels()
    labels.extend([
        label[0],
        label[1],
    ])
    handles.extend(
        [handle[0], handle[1]])
    ax.legend(handles,labels,fontsize=24,loc='lower left',frameon=False)
    plt.savefig(output_file, format="png")

a = pd.read_excel(r'Clinical_Tasks/OP-OS(EC).xlsx')
km_analysis(a['GynoMRFound'],a['OS_Time'],a['OS_Event'],'OP-OS(EC).jpg','os')
a = pd.read_excel(r'Clinical_Tasks/OP-OS(CC).xlsx')
km_analysis(a['GynoMRFound'],a['OS_Time'],a['OS_Event'],'OP-OS(CC).jpg','os')