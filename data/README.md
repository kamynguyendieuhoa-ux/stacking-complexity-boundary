# 数据集说明

本实验使用了 8 个公开数据集，涵盖小样本、中等规模、大规模分类与回归任务，并包含平衡与极度不平衡场景。所有数据集均可从公开来源获取，详细信息如下。

## 数据集概览

| 数据集名称 | 任务类型 | 样本数 | 特征数（数值/类别） | 类别数 | 不平衡比例（若相关） | 来源 |
|------------|----------|--------|----------------------|--------|----------------------|------|
| Iris       | 多分类   | 150    | 4 (4/0)              | 3      | 平衡                 | UCI  |
| Wine       | 多分类   | 178    | 13 (13/0)            | 3      | 平衡                 | UCI  |
| Telco Customer Churn | 二分类 | 7,043 | 19 (3/16)            | 2      | 26.5% 正类           | Kaggle |
| Bank Marketing | 二分类 | 45,211 | 16 (7/9)             | 2      | 11.7% 正类           | UCI  |
| Adult Income | 二分类 | 48,842 | 14 (6/8)             | 2      | 24.1% 正类           | UCI  |
| Credit Card Fraud | 二分类 | 284,807 | 30 (30/0)            | 2      | 0.17% 正类           | Kaggle |
| California Housing | 回归 | 20,640 | 8 (8/0)               | -      | -                    | scikit-learn |
| Ames Housing | 回归 | 2,930 | 80 (38/42)            | -      | -                    | Kaggle |

## 数据获取与准备

### 可直接通过 Python 库加载的数据集
- **Iris**、**Wine**、**California Housing**：使用 `sklearn.datasets` 中的 `load_iris()`、`load_wine()`、`fetch_california_housing()` 即可加载。
- **Adult**、**Ames Housing**：使用 `sklearn.datasets.fetch_openml` 获取，例如：
  ```python
  from sklearn.datasets import fetch_openml
  adult = fetch_openml('adult', version=2, as_frame=True)
  ames = fetch_openml('house_prices', version=1, as_frame=True)
  需手动下载的数据集
以下数据集需从 Kaggle 或 UCI 下载原始 Excel 文件，并放置在 data/raw/ 目录下（若目录不存在请自行创建）。注意：代码中的文件路径需与本地存放位置一致，默认代码中使用的是绝对路径，请根据实际情况修改为相对路径或更新路径。1. Telco Customer Churn
文件名：电信客户流失.xlsx

下载地址：Kaggle - Telco Customer Churn

说明：下载后重命名为 电信客户流失.xlsx（或保持原名，并在代码中相应修改）。

2. Bank Marketing
文件名：Churn_Modelling.xlsx

下载地址：原数据集为 CSV 格式，但代码中读取 Excel。可从 UCI Bank Marketing 下载，或使用 Kaggle 上的 Churn Modelling 数据集，其中包含 Excel 版本。请确保文件名为 Churn_Modelling.xlsx。

3. Credit Card Fraud
文件名：creditcard.xlsx

下载地址：Kaggle - Credit Card Fraud Detection

说明：原始数据为 CSV 格式（creditcard.csv），代码中读取 Excel，请先转换为 Excel 格式或修改代码中的读取函数。建议使用 pd.read_csv() 直接读取 CSV，并相应调整代码。

数据存放结构
text
data/
├── raw/                       # 存放手动下载的原始文件
│   ├── 电信客户流失.xlsx
│   ├── Churn_Modelling.xlsx
│   └── creditcard.xlsx        # 或 creditcard.csv
└── README.md                  # 本说明文件
数据预处理
所有数据集在实验前均经过以下统一预处理（详见论文 3.1 节）：

数值特征：标准化（z-score），即减去训练集均值并除以标准差。

类别特征：独热编码（one-hot encoding），处理未知类别时忽略。

缺失值：数值型特征用训练集的中位数填充；类别型特征用训练集的众数填充。

数据划分：按 60% 训练、20% 验证、20% 测试随机划分。分类任务采用分层抽样保持类别比例。

随机种子：使用 42、43、44 三个种子独立重复三次划分。

注意事项
若你修改了数据文件的存放位置或文件名，请同步修改 experiments/run_experiments.py 中对应数据加载函数的路径。

部分数据集（如 Adult、Ames）可通过 fetch_openml 自动下载，无需手动存放，但确保网络通畅。

信用卡欺诈数据集较大（约 150MB），下载后请确认文件完整性。

如需复现实验，请确保所有数据准备就绪后，运行主实验脚本即可自动完成预处理和模型训练。

