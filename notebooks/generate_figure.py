import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 设置绘图样式
sns.set_style('whitegrid')
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

# 创建输出目录
output_dir = 'figures'
os.makedirs(output_dir, exist_ok=True)

# 读取CSV文件
df = pd.read_csv('exp_results_detailed_phase2.csv')

# 统一线性模型名称：回归中的'Linear'替换为'LR'
df['meta_model'] = df['meta_model'].replace({'Linear': 'LR'})

# 定义要使用的数据集（论文中出现的8个）
datasets_of_interest = [
    'iris', 'wine', 'telco', 'bank', 'adult',
    'creditcard', 'california_housing', 'ames_housing'
]
df = df[df['dataset'].isin(datasets_of_interest)].copy()

# 定义元模型顺序（用于图表顺序）
model_order = ['AVG', 'W-AVG', 'LR', 'Ridge', 'MLP', 'RF', 'XGB-Default', 'XGB-Tuned']
model_rename = {
    'AVG': 'Simple Avg',
    'W-AVG': 'Weighted Avg',
    'LR': 'Logistic/Linear',
    'Ridge': 'Ridge',
    'MLP': 'MLP',
    'RF': 'Random Forest',
    'XGB-Default': 'XGBoost (default)',
    'XGB-Tuned': 'XGBoost (tuned)'
}

# 定义每个数据集的性能指标（根据任务类型）
metric_mapping = {
    'iris': 'test_f1_macro',
    'wine': 'test_f1_macro',
    'telco': 'test_auc',
    'bank': 'test_auc',
    'adult': 'test_auc',
    'creditcard': 'test_auc_pr',
    'california_housing': 'test_r2',
    'ames_housing': 'test_r2'
}

# 任务类型（用于图例）
task_type_map = {
    'iris': 'Multiclass',
    'wine': 'Multiclass',
    'telco': 'Binary',
    'bank': 'Binary',
    'adult': 'Binary',
    'creditcard': 'Binary (imbalanced)',
    'ames_housing': 'Regression',
    'california_housing': 'Regression'
}

# 样本量（根据常见数据集大小，可手动调整或从数据推断）
sample_size_map = {
    'iris': 150,
    'wine': 178,
    'telco': 7043,
    'bank': 45211,
    'adult': 48842,
    'creditcard': 284807,
    'california_housing': 20640,
    'ames_housing': 1460
}

# 计算每个数据集上每个模型的均值和标准差（三个种子）
agg_dict = {}
for ds in datasets_of_interest:
    subset = df[df['dataset'] == ds].copy()
    metric = metric_mapping[ds]

    # 确定训练指标列（用于泛化差距）
    if ds in ['california_housing', 'ames_housing']:
        train_col = 'train_r2'
        test_col = 'test_r2'
    elif ds in ['iris', 'wine']:
        train_col = 'train_f1_macro'
        test_col = 'test_f1_macro'
    else:
        train_col = 'train_auc'
        test_col = 'test_auc'

    # 计算泛化差距（训练 - 测试）
    subset['gen_gap'] = subset[train_col] - subset[test_col]

    # 分组聚合
    grouped = subset.groupby('meta_model').agg(
        mean_perf=(metric, 'mean'),
        std_perf=(metric, 'std'),
        mean_train_time=('train_time', 'mean'),
        std_train_time=('train_time', 'std'),
        mean_gen_gap=('gen_gap', 'mean'),
        std_gen_gap=('gen_gap', 'std')
    ).reset_index()

    # 确保模型顺序
    grouped['meta_model'] = pd.Categorical(grouped['meta_model'], categories=model_order, ordered=True)
    grouped = grouped.sort_values('meta_model')
    agg_dict[ds] = grouped

# 合并所有数据集的结果到一个DataFrame，便于绘图
agg_all = pd.concat([g.assign(dataset=ds) for ds, g in agg_dict.items()], ignore_index=True)

# 图1: Iris & Wine 测试F1-macro条形图
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for i, ds in enumerate(['iris', 'wine']):
    ax = axes[i]
    data = agg_dict[ds]
    x = data['meta_model'].map(model_rename)
    y = data['mean_perf']
    yerr = data['std_perf']
    bars = ax.bar(x, y, yerr=yerr, capsize=5, color=sns.color_palette('viridis', len(data)))
    ax.set_ylim(0.85, 1.02)
    ax.set_ylabel('Test F1-macro' if ds == 'iris' else '')
    ax.set_title(f'{ds.capitalize()} Dataset')
    ax.tick_params(axis='x', rotation=45)
    ax.axhline(y=1.0, linestyle='--', color='gray', alpha=0.5)
fig.suptitle('Figure 1: Small-sample classification (Iris, Wine)', y=1.02)
plt.tight_layout()
plt.savefig(f'{output_dir}/fig1_iris_wine_f1.png')
plt.show()

# 图2: Telco & Bank 测试AUC条形图
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for i, ds in enumerate(['telco', 'bank']):
    ax = axes[i]
    data = agg_dict[ds]
    x = data['meta_model'].map(model_rename)
    y = data['mean_perf']
    yerr = data['std_perf']
    bars = ax.bar(x, y, yerr=yerr, capsize=5, color=sns.color_palette('magma', len(data)))
    ax.set_ylim(0.82, 0.88)
    ax.set_ylabel('Test AUC-ROC' if ds == 'telco' else '')
    ax.set_title(f'{ds.capitalize()} Dataset')
    ax.tick_params(axis='x', rotation=45)
fig.suptitle('Figure 2: Medium-scale classification (Telco, Bank)', y=1.02)
plt.tight_layout()
plt.savefig(f'{output_dir}/fig2_telco_bank_auc.png')
plt.show()

# 图3: Adult 测试AUC条形图
fig, ax = plt.subplots(figsize=(8, 5))
data = agg_dict['adult']
x = data['meta_model'].map(model_rename)
y = data['mean_perf']
yerr = data['std_perf']
bars = ax.bar(x, y, yerr=yerr, capsize=5, color=sns.color_palette('plasma', len(data)))
ax.set_ylim(0.84, 0.88)
ax.set_ylabel('Test AUC-ROC')
ax.set_title('Figure 3: Large-scale classification (Adult)')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(f'{output_dir}/fig3_adult_auc.png')
plt.show()

# 图4: CreditCard 测试AUC-PR条形图
fig, ax = plt.subplots(figsize=(8, 5))
data = agg_dict['creditcard']
x = data['meta_model'].map(model_rename)
y = data['mean_perf']
yerr = data['std_perf']
bars = ax.bar(x, y, yerr=yerr, capsize=5, color=sns.color_palette('cividis', len(data)))
ax.set_ylim(0.8, 0.95)
ax.set_ylabel('Test AUC-PR')
ax.set_title('Figure 4: Large-scale imbalanced classification (Credit Card)')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(f'{output_dir}/fig4_creditcard_aucpr.png')
plt.show()

# 图5: California & Ames 测试R²条形图
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for i, ds in enumerate(['california_housing', 'ames_housing']):
    ax = axes[i]
    data = agg_dict[ds]
    x = data['meta_model'].map(model_rename)
    y = data['mean_perf']
    yerr = data['std_perf']
    bars = ax.bar(x, y, yerr=yerr, capsize=5, color=sns.color_palette('coolwarm', len(data)))
    if ds == 'california_housing':
        ax.set_ylim(0.7, 0.85)
        ax.set_ylabel('Test $R^2$')
        ax.set_title('California Housing')
    else:
        ax.set_ylim(0.5, 1.0)
        ax.set_title('Ames Housing')
    ax.tick_params(axis='x', rotation=45)
fig.suptitle('Figure 5: Regression tasks (California, Ames)', y=1.02)
plt.tight_layout()
plt.savefig(f'{output_dir}/fig5_regression_r2.png')
plt.show()

# 图6: 泛化差距热力图
# 构建泛化差距矩阵
gen_gap_matrix = pd.DataFrame(index=datasets_of_interest, columns=model_order)
for ds in datasets_of_interest:
    data = agg_dict[ds]
    for model in model_order:
        row = data[data['meta_model'] == model]
        if not row.empty:
            gen_gap_matrix.loc[ds, model] = row['mean_gen_gap'].values[0]
gen_gap_matrix = gen_gap_matrix.astype(float)

# 重命名行列
gen_gap_matrix.index = [ds.replace('_', ' ').title() for ds in gen_gap_matrix.index]
gen_gap_matrix.columns = [model_rename[m] for m in gen_gap_matrix.columns]

# 绘制热力图
fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(gen_gap_matrix, annot=True, fmt='.3f', cmap='Reds_r', center=0,
            linewidths=0.5, cbar_kws={'label': 'Generalization Gap'}, ax=ax)
ax.set_title('Figure 6: Generalization Gap (Train - Test) across datasets')
plt.tight_layout()
plt.savefig(f'{output_dir}/fig6_gen_gap_heatmap.png')
plt.show()

# 图7: 训练时间对数箱线图
# 提取所有训练时间，并取对数
train_times = []
for ds in datasets_of_interest:
    for model in model_order:
        subset = df[(df['dataset'] == ds) & (df['meta_model'] == model)]
        for t in subset['train_time']:
            train_times.append({
                'dataset': ds,
                'model': model_rename[model],
                'train_time': t
            })
train_times_df = pd.DataFrame(train_times)

fig, ax = plt.subplots(figsize=(10, 6))
sns.boxplot(x='model', y='train_time', data=train_times_df, ax=ax, palette='Set2')
ax.set_yscale('log')
ax.set_ylabel('Training Time (seconds, log scale)')
ax.set_xlabel('Meta-model')
ax.set_title('Figure 7: Training time distribution across datasets')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(f'{output_dir}/fig7_train_time_boxplot.png')
plt.show()

# 图8: 时间-性能散点图（以Ridge为基准）
# 计算每个数据集上每个模型相对于Ridge的性能提升百分比
ridge_perf = {}
for ds in datasets_of_interest:
    data = agg_dict[ds]
    ridge_row = data[data['meta_model'] == 'Ridge']
    if not ridge_row.empty:
        ridge_perf[ds] = ridge_row['mean_perf'].values[0]

rel_improve = []
for ds in datasets_of_interest:
    data = agg_dict[ds]
    base = ridge_perf[ds]
    for _, row in data.iterrows():
        model = row['meta_model']
        if model == 'Ridge':
            continue
        perf = row['mean_perf']
        imp = (perf - base) / base * 100
        train_time = row['mean_train_time']
        rel_improve.append({
            'dataset': ds,
            'model': model_rename[model],
            'improvement_pct': imp,
            'train_time': train_time,
            'task_type': task_type_map[ds]
        })
rel_df = pd.DataFrame(rel_improve)

fig, ax = plt.subplots(figsize=(10, 6))
markers = {'Binary': 'o', 'Binary (imbalanced)': 's', 'Multiclass': '^', 'Regression': 'D'}
# 使用 hue 映射模型，避免颜色冲突
for task, marker in markers.items():
    subset = rel_df[rel_df['task_type'] == task]
    if not subset.empty:
        sns.scatterplot(data=subset, x='train_time', y='improvement_pct', hue='model',
                        style='task_type', markers=[marker], s=100, ax=ax, legend=False)

ax.set_xscale('log')
ax.set_xlabel('Training Time (seconds, log scale)')
ax.set_ylabel('Performance improvement over Ridge (%)')
ax.set_title('Figure 8: Time vs. Performance (Ridge as baseline)')
ax.axhline(y=0, linestyle='--', color='gray', alpha=0.7)

# 手动添加图例（按模型）
handles, labels = ax.get_legend_handles_labels()
# 移除重复的图例条目
unique = dict(zip(labels, handles))
ax.legend(unique.values(), unique.keys(), bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(f'{output_dir}/fig8_time_performance_scatter.png')
plt.show()

# 图9: 复杂度边界可视化（样本量 vs XGB-Tuned相对Ridge的提升）
xgb_imp = []
for ds in datasets_of_interest:
    data = agg_dict[ds]
    ridge_row = data[data['meta_model'] == 'Ridge']
    xgb_row = data[data['meta_model'] == 'XGB-Tuned']
    if not ridge_row.empty and not xgb_row.empty:
        base = ridge_row['mean_perf'].values[0]
        xgb_perf = xgb_row['mean_perf'].values[0]
        imp = (xgb_perf - base) / base * 100
        xgb_imp.append({
            'dataset': ds,
            'sample_size': sample_size_map[ds],
            'improvement_pct': imp,
            'task_type': task_type_map[ds]
        })
xgb_df = pd.DataFrame(xgb_imp)

fig, ax = plt.subplots(figsize=(10, 6))
marker_styles = {'Binary': 'o', 'Binary (imbalanced)': 's', 'Multiclass': '^', 'Regression': 'D'}
colors = {'Binary': 'blue', 'Binary (imbalanced)': 'red', 'Multiclass': 'green', 'Regression': 'orange'}

for task, group in xgb_df.groupby('task_type'):
    ax.scatter(group['sample_size'], group['improvement_pct'],
               marker=marker_styles[task], s=100, label=task, color=colors[task], alpha=0.8)

ax.set_xscale('log')
ax.set_xlabel('Sample size (log scale)')
ax.set_ylabel('XGBoost (tuned) improvement over Ridge (%)')
ax.set_title('Figure 9: Complexity boundary: sample size vs. gain from complex model')
ax.axhline(y=0, linestyle='--', color='gray', alpha=0.7)

# 标注数据点
for _, row in xgb_df.iterrows():
    ax.annotate(row['dataset'].replace('_', ' ').title(),
                (row['sample_size'], row['improvement_pct']),
                xytext=(5, 5), textcoords='offset points', fontsize=8)

ax.legend(title='Task type')
plt.tight_layout()
plt.savefig(f'{output_dir}/fig9_complexity_boundary.png')
plt.show()

print("所有图表已生成并保存至 'figures' 文件夹。")