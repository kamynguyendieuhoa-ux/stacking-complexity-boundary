# Stacking 集成中元模型复杂性的边界研究

本仓库包含论文《Stacking集成中元模型复杂性的边界研究——基于多数据集的实证研究》的完整实验代码、数据说明、实验结果及图表。

## 论文信息

- **标题**：Stacking集成中元模型复杂性的边界研究——基于多数据集的实证研究  
- **作者**：lixiaowei

项目结构

环境配置
本项目使用 Python 3.9 开发，推荐使用虚拟环境管理依赖。安装所需包：

数据准备
详细的数据集来源、获取方式及预处理步骤请参见 data/README.md。

运行实验
执行以下命令运行全部实验：

bash
python experiments/run_experiments.py
脚本会自动完成：

数据加载与预处理

基模型 5 折交叉验证生成元特征

8 种元模型的训练与评估

结果保存至 results/exp_results_detailed_phase2.csv

实验结果包括每个数据集、每个随机种子、每个元模型的详细性能指标（AUC、F1、R²、训练时间、泛化差距等）。

生成图表
确保 results/exp_results_detailed_phase2.csv 已存在，运行以下命令生成论文中的图1-9：

bash
python notebooks/generate_figures.py
生成的图表将自动保存至 results/figures/ 目录下。

结果复现
原始详细结果：results/exp_results_detailed_phase2.csv

分类任务汇总表：results/classification_summary.csv

回归任务汇总表：results/regression_summary.csv

论文所有图表：results/figures/

所有结果均基于三个随机种子（42, 43, 44）的重复实验，报告中为均值±标准差

联系方式：3365931359@qq.com
