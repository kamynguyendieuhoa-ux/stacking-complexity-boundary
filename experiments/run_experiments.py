"""
动态Stacking架构对比研究 - 第二阶段数据集扩展实验（修复creditcard维度问题）
包含数据集：Telco, Bank, Breast Cancer, Adult, California Housing,
            Iris, Wine, Credit Card Fraud, Ames Housing
支持二分类、多分类和回归任务
"""

import time
import warnings
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

# sklearn 数据集与工具
from sklearn.datasets import load_breast_cancer, fetch_california_housing, load_iris, load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

# 基模型 - 分类
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB

# 基模型 - 回归
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor

# 元模型 - 分类
from sklearn.linear_model import LogisticRegression as MetaLR
from sklearn.linear_model import RidgeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier as MetaRF
from xgboost import XGBClassifier

# 元模型 - 回归
from sklearn.linear_model import LinearRegression as MetaLinear
from sklearn.linear_model import Ridge as MetaRidge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor as MetaRFReg
from xgboost import XGBRegressor as MetaXGBReg

# 评估指标
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                             mean_squared_error, mean_absolute_error, r2_score,
                             average_precision_score)

# OpenML 用于 Adult 和 Ames Housing 数据集
from sklearn.datasets import fetch_openml

warnings.filterwarnings('ignore')

# ====================== 自定义元模型（支持多分类）======================
class SimpleAverageClassifier(BaseEstimator, ClassifierMixin):
    """
    简单平均：对基模型概率取算术平均，支持多分类。
    输入元特征形状：(n_samples, n_base_models * n_classes)
    """
    def __init__(self):
        self.classes_ = None
        self.n_classes_ = None
        self.n_base_models_ = None

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.n_base_models_ = X.shape[1] // self.n_classes_
        if X.shape[1] % self.n_classes_ != 0:
            raise ValueError("元特征维度必须能被类别数整除")
        return self

    def predict_proba(self, X):
        X_reshaped = X.reshape(-1, self.n_base_models_, self.n_classes_)
        avg_probs = np.mean(X_reshaped, axis=1)
        avg_probs = avg_probs / avg_probs.sum(axis=1, keepdims=True)
        return avg_probs

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)


class WeightedAverageClassifier(BaseEstimator, ClassifierMixin):
    """
    加权平均：学习一组非负权重（所有类别共享），对基模型概率进行凸组合。
    输入元特征形状：(n_samples, n_base_models * n_classes)
    优化目标：最小化多类交叉熵
    """
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.classes_ = None
        self.n_classes_ = None
        self.n_base_models_ = None
        self.weights_ = None

    def fit(self, X, y):
        np.random.seed(self.random_state)
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        self.n_base_models_ = X.shape[1] // self.n_classes_
        if X.shape[1] % self.n_classes_ != 0:
            raise ValueError("元特征维度必须能被类别数整除")

        y_onehot = np.zeros((len(y), self.n_classes_))
        y_onehot[np.arange(len(y)), y] = 1

        w0 = np.zeros(self.n_base_models_)

        def neg_log_likelihood(w, X, y_onehot):
            weights = softmax(w)
            X_reshaped = X.reshape(-1, self.n_base_models_, self.n_classes_)
            weighted = np.einsum('ijk,j->ik', X_reshaped, weights)
            probs = softmax(weighted, axis=1)
            eps = 1e-15
            probs = np.clip(probs, eps, 1 - eps)
            loss = -np.mean(np.sum(y_onehot * np.log(probs), axis=1))
            return loss

        result = minimize(neg_log_likelihood, w0, args=(X, y_onehot),
                          method='L-BFGS-B', options={'maxiter': 1000, 'disp': False})
        if not result.success:
            warnings.warn(f"加权平均优化未收敛: {result.message}")
        self.weights_ = softmax(result.x)
        return self

    def predict_proba(self, X):
        if self.weights_ is None:
            raise RuntimeError("模型尚未训练")
        X_reshaped = X.reshape(-1, self.n_base_models_, self.n_classes_)
        weighted = np.einsum('ijk,j->ik', X_reshaped, self.weights_)
        probs = softmax(weighted, axis=1)
        return probs

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)


class SimpleAverageRegressor(BaseEstimator, RegressorMixin):
    """回归：简单平均（对基模型预测值取算术平均）"""
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.mean(X, axis=1)


class WeightedAverageRegressor(BaseEstimator, RegressorMixin):
    """
    回归：加权平均（学习非负权重凸组合，最小化均方误差）
    使用 softmax 参数化权重，优化 MSE
    """
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.weights_ = None

    def fit(self, X, y):
        np.random.seed(self.random_state)
        n_models = X.shape[1]
        w0 = np.zeros(n_models)

        def mse_loss(w, X, y):
            weights = softmax(w)
            pred = np.dot(X, weights)
            return np.mean((pred - y) ** 2)

        result = minimize(mse_loss, w0, args=(X, y),
                          method='L-BFGS-B', options={'maxiter': 1000, 'disp': False})
        if not result.success:
            warnings.warn(f"加权平均优化未收敛: {result.message}")
        self.weights_ = softmax(result.x)
        return self

    def predict(self, X):
        if self.weights_ is None:
            raise RuntimeError("模型尚未训练")
        return np.dot(X, self.weights_)


# ====================== 数据加载与预处理 ======================
def load_telco(filepath):
    df = pd.read_excel(filepath)
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    y = df.pop('Churn').values
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    return df, y, 'classification'

def load_bank(filepath):
    df = pd.read_excel(filepath)
    drop_cols = ['RowNumber', 'CustomerId', 'Surname']
    df.drop([c for c in drop_cols if c in df.columns], axis=1, inplace=True, errors='ignore')
    y = df.pop('Exited').values
    return df, y, 'classification'

def load_breast_cancer_data(random_state=42):
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    return X, y, 'classification'

def load_adult_data(random_state=42):
    adult = fetch_openml('adult', version=2, as_frame=True, parser='pandas')
    X, y = adult.data, adult.target
    y = (y == '>50K').astype(int)
    return X, y, 'classification'

def load_california_housing_data(random_state=42):
    data = fetch_california_housing(as_frame=True)
    X, y = data.data, data.target
    return X, y, 'regression'

# ====================== 第二阶段新增数据集 ======================
def load_iris_data(random_state=42):
    data = load_iris(as_frame=True)
    X, y = data.data, data.target
    return X, y, 'classification'

def load_wine_data(random_state=42):
    data = load_wine(as_frame=True)
    X, y = data.data, data.target
    return X, y, 'classification'

def load_creditcard_data(random_state=42):
    filepath = r'C:\Users\AHS\Desktop\creditcard.xlsx'
    df = pd.read_excel(filepath)
    if 'Time' in df.columns:
        df.drop('Time', axis=1, inplace=True)
    y = df.pop('Class').values
    X = df
    return X, y, 'classification'

def load_ames_housing_data(random_state=42):
    ames = fetch_openml('house_prices', version=1, as_frame=True, parser='pandas')
    X, y = ames.data, ames.target
    return X, y, 'regression'

def get_column_names_by_dtype(X, numerical_dtypes=[np.number], categorical_dtypes=[object]):
    numerical_cols = X.select_dtypes(include=numerical_dtypes).columns.tolist()
    categorical_cols = X.select_dtypes(include=categorical_dtypes).columns.tolist()
    return numerical_cols, categorical_cols

def preprocess_data(X_train, X_val, X_test, numerical_cols, categorical_cols):
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols)
    ])
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)
    return X_train_processed, X_val_processed, X_test_processed, preprocessor


# ====================== 基模型定义 ======================
def get_base_classifiers(random_state=42, class_weight=None):
    models = [
        ('LR', LogisticRegression(max_iter=1000, random_state=random_state,
                                  class_weight=class_weight if class_weight else None)),
        ('KNN', KNeighborsClassifier(n_neighbors=15, weights='distance')),
        ('DT', DecisionTreeClassifier(max_depth=5, random_state=random_state,
                                      class_weight=class_weight if class_weight else None)),
        ('RF', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state,
                                      class_weight=class_weight if class_weight else None)),
        ('GB', GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                          random_state=random_state)),
        ('NB', GaussianNB()),
    ]
    return models

def get_base_regressors(random_state=42):
    return [
        ('Linear', LinearRegression()),
        ('KNN', KNeighborsRegressor(n_neighbors=15, weights='distance')),
        ('DT', DecisionTreeRegressor(max_depth=5, random_state=random_state)),
        ('RF', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=random_state)),
        ('GB', GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=random_state)),
        ('Ridge', Ridge(alpha=1.0, random_state=random_state)),
    ]


# ====================== 元特征生成 ======================
def generate_meta_features(base_models, X_train, y_train, X_val, X_test,
                           task_type, cv=5, random_state=42):
    if task_type == 'classification':
        n_classes = len(np.unique(y_train))
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
        cv_splitter = skf.split(X_train, y_train)
    else:
        n_classes = 1
        kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
        cv_splitter = kf.split(X_train)

    n_train = X_train.shape[0]
    n_val = X_val.shape[0]
    n_test = X_test.shape[0]
    n_models = len(base_models)

    if task_type == 'classification':
        train_meta = np.zeros((n_train, n_models * n_classes))
        val_meta = np.zeros((n_val, n_models * n_classes))
        test_meta = np.zeros((n_test, n_models * n_classes))
    else:
        train_meta = np.zeros((n_train, n_models))
        val_meta = np.zeros((n_val, n_models))
        test_meta = np.zeros((n_test, n_models))

    for fold, (train_idx, val_idx) in enumerate(cv_splitter):
        X_fold_train = X_train[train_idx]
        y_fold_train = y_train[train_idx]
        X_fold_val = X_train[val_idx]

        fold_trained = {}
        for i, (name, model) in enumerate(base_models):
            m = deepcopy(model)
            m.fit(X_fold_train, y_fold_train)

            if task_type == 'classification':
                proba = m.predict_proba(X_fold_val)
                start_col = i * n_classes
                end_col = (i + 1) * n_classes
                train_meta[val_idx, start_col:end_col] = proba
            else:
                pred = m.predict(X_fold_val)
                train_meta[val_idx, i] = pred

            fold_trained[name] = m

        for i, (name, _) in enumerate(base_models):
            m = fold_trained[name]
            if task_type == 'classification':
                proba_val = m.predict_proba(X_val)
                proba_test = m.predict_proba(X_test)
                start_col = i * n_classes
                end_col = (i + 1) * n_classes
                val_meta[:, start_col:end_col] += proba_val / cv
                test_meta[:, start_col:end_col] += proba_test / cv
            else:
                val_meta[:, i] += m.predict(X_val) / cv
                test_meta[:, i] += m.predict(X_test) / cv

    return train_meta, val_meta, test_meta, (n_classes if task_type == 'classification' else 1)


# ====================== 元模型字典 ======================
def get_meta_classifiers(random_state=42):
    return {
        'AVG': SimpleAverageClassifier(),
        'W-AVG': WeightedAverageClassifier(random_state=random_state),
        'LR': MetaLR(C=1.0, max_iter=1000, random_state=random_state),
        'Ridge': RidgeClassifier(alpha=1.0, random_state=random_state),
        'MLP': MLPClassifier(hidden_layer_sizes=(50,), activation='relu',
                             alpha=0.0001, max_iter=500, random_state=random_state),
        'RF': MetaRF(n_estimators=100, max_depth=5, random_state=random_state),
        'XGB-Default': None,
        'XGB-Tuned': None
    }

def get_meta_regressors(random_state=42):
    return {
        'AVG': SimpleAverageRegressor(),
        'W-AVG': WeightedAverageRegressor(random_state=random_state),
        'Linear': MetaLinear(),
        'Ridge': MetaRidge(alpha=1.0, random_state=random_state),
        'MLP': MLPRegressor(hidden_layer_sizes=(50,), activation='relu',
                            alpha=0.0001, max_iter=500, random_state=random_state),
        'RF': MetaRFReg(n_estimators=100, max_depth=5, random_state=random_state),
        'XGB-Default': None,
        'XGB-Tuned': None
    }


# ====================== 实验主流程 ======================
def run_experiment(dataset_name, data_loader_func, random_seed, results_container):
    print(f"\n========== 数据集: {dataset_name} | 随机种子: {random_seed} ==========")
    np.random.seed(random_seed)

    X, y, task_type = data_loader_func()
    n_classes = len(np.unique(y)) if task_type == 'classification' else None

    # 划分
    stratify = y if task_type == 'classification' else None
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=stratify, random_state=random_seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5,
        stratify=(y_temp if task_type == 'classification' else None),
        random_state=random_seed)

    y_train = np.array(y_train)
    y_val = np.array(y_val)
    y_test = np.array(y_test)

    # 预处理
    numerical_cols, categorical_cols = get_column_names_by_dtype(X_train)
    X_train_processed, X_val_processed, X_test_processed, _ = preprocess_data(
        X_train, X_val, X_test, numerical_cols, categorical_cols)

    # 基模型
    if task_type == 'classification':
        if dataset_name == 'creditcard':
            base_models = get_base_classifiers(random_state=random_seed, class_weight='balanced')
        else:
            base_models = get_base_classifiers(random_state=random_seed)
        meta_models_template = get_meta_classifiers(random_state=random_seed)
    else:
        base_models = get_base_regressors(random_state=random_seed)
        meta_models_template = get_meta_regressors(random_state=random_seed)

    # 元特征
    train_meta, val_meta, test_meta, meta_n_classes = generate_meta_features(
        base_models, X_train_processed, y_train, X_val_processed, X_test_processed,
        task_type, cv=5, random_state=random_seed)

    # 遍历元模型
    for meta_name, meta_model_template in meta_models_template.items():
        # 动态创建 XGB 模型
        if meta_name.startswith('XGB'):
            if task_type == 'classification':
                if n_classes == 2:
                    objective = 'binary:logistic'
                    eval_metric = 'logloss'
                    num_class = None
                else:
                    objective = 'multi:softprob'
                    eval_metric = 'mlogloss'
                    num_class = n_classes
                if meta_name == 'XGB-Default':
                    meta_model = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
                                               use_label_encoder=False, eval_metric=eval_metric,
                                               objective=objective, random_state=random_seed,
                                               verbosity=0)
                else:
                    meta_model = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4,
                                               subsample=0.8, colsample_bytree=0.8, reg_lambda=1,
                                               early_stopping_rounds=10, eval_metric=eval_metric,
                                               use_label_encoder=False, objective=objective,
                                               random_state=random_seed, verbosity=0)
                if num_class is not None:
                    meta_model.set_params(num_class=num_class)
            else:  # regression
                if meta_name == 'XGB-Default':
                    meta_model = MetaXGBReg(n_estimators=100, learning_rate=0.1, max_depth=3,
                                            random_state=random_seed, verbosity=0)
                else:
                    meta_model = MetaXGBReg(n_estimators=200, learning_rate=0.05, max_depth=4,
                                            subsample=0.8, colsample_bytree=0.8, reg_lambda=1,
                                            early_stopping_rounds=10, eval_metric='rmse',
                                            random_state=random_seed, verbosity=0)
        else:
            meta_model = meta_model_template
            if meta_model is None:
                continue

        print(f"  训练元模型: {meta_name} ...")
        train_start = time.time()

        if meta_name == 'XGB-Tuned' and hasattr(meta_model, 'early_stopping_rounds'):
            meta_model.fit(train_meta, y_train,
                           eval_set=[(val_meta, y_val)],
                           verbose=False)
        else:
            meta_model.fit(train_meta, y_train)

        train_time = time.time() - train_start

        # ---------- 预测训练集 ----------
        if hasattr(meta_model, 'predict_proba'):
            train_pred_proba = meta_model.predict_proba(train_meta)
            train_pred = meta_model.predict(train_meta)
        elif hasattr(meta_model, 'decision_function'):
            train_pred = meta_model.predict(train_meta)
            train_decision = meta_model.decision_function(train_meta)
            if train_decision.ndim == 1 or train_decision.shape[1] == 1:
                train_pred_proba = 1 / (1 + np.exp(-train_decision.ravel()))
            else:
                train_pred_proba = None
        else:
            train_pred = meta_model.predict(train_meta)
            train_pred_proba = None

        # ---------- 预测测试集 ----------
        infer_start = time.time()
        if hasattr(meta_model, 'predict_proba'):
            test_pred_proba = meta_model.predict_proba(test_meta)
            test_pred = meta_model.predict(test_meta)
        elif hasattr(meta_model, 'decision_function'):
            test_pred = meta_model.predict(test_meta)
            test_decision = meta_model.decision_function(test_meta)
            if test_decision.ndim == 1 or test_decision.shape[1] == 1:
                test_pred_proba = 1 / (1 + np.exp(-test_decision.ravel()))
            else:
                test_pred_proba = None
        else:
            test_pred = meta_model.predict(test_meta)
            test_pred_proba = None
        infer_time = time.time() - infer_start

        # 初始化结果
        result = {
            'dataset': dataset_name,
            'task_type': task_type,
            'n_classes': n_classes if n_classes else 1,
            'seed': random_seed,
            'meta_model': meta_name,
            'train_time': train_time,
            'infer_time': infer_time,
            'train_auc': np.nan, 'test_auc': np.nan,
            'train_acc': np.nan, 'test_acc': np.nan,
            'train_f1_macro': np.nan, 'test_f1_macro': np.nan,
            'test_auc_macro': np.nan,
            'test_auc_pr': np.nan,
            'train_mse': np.nan, 'test_mse': np.nan,
            'train_mae': np.nan, 'test_mae': np.nan,
            'train_r2': np.nan, 'test_r2': np.nan,
            'gen_gap_auc': np.nan,
        }

        if task_type == 'classification':
            train_acc = accuracy_score(y_train, train_pred)
            test_acc = accuracy_score(y_test, test_pred)
            result['train_acc'] = train_acc
            result['test_acc'] = test_acc

            test_f1 = f1_score(y_test, test_pred, average='macro')
            result['test_f1_macro'] = test_f1

            if train_pred_proba is not None:
                if n_classes == 2:
                    # 二分类：确保提取正类概率
                    if train_pred_proba.ndim == 2:
                        train_auc = roc_auc_score(y_train, train_pred_proba[:, 1])
                        test_auc = roc_auc_score(y_test, test_pred_proba[:, 1])
                    else:
                        train_auc = roc_auc_score(y_train, train_pred_proba)
                        test_auc = roc_auc_score(y_test, test_pred_proba)
                    result['train_auc'] = train_auc
                    result['test_auc'] = test_auc
                    result['gen_gap_auc'] = train_auc - test_auc

                    # 对信用卡欺诈计算 AUC-PR
                    if dataset_name == 'creditcard':
                        if test_pred_proba.ndim == 2:
                            pos_proba = test_pred_proba[:, 1]
                        else:
                            pos_proba = test_pred_proba
                        test_auc_pr = average_precision_score(y_test, pos_proba)
                        result['test_auc_pr'] = test_auc_pr
                else:
                    # 多分类：使用 macro AUC
                    try:
                        test_auc_macro = roc_auc_score(y_test, test_pred_proba, multi_class='ovr', average='macro')
                        result['test_auc_macro'] = test_auc_macro
                    except:
                        pass
        else:
            # 回归指标
            train_mse = mean_squared_error(y_train, train_pred)
            train_mae = mean_absolute_error(y_train, train_pred)
            train_r2 = r2_score(y_train, train_pred)
            test_mse = mean_squared_error(y_test, test_pred)
            test_mae = mean_absolute_error(y_test, test_pred)
            test_r2 = r2_score(y_test, test_pred)
            result.update({
                'train_mse': train_mse, 'test_mse': test_mse,
                'train_mae': train_mae, 'test_mae': test_mae,
                'train_r2': train_r2, 'test_r2': test_r2
            })

        results_container.append(result)
        print(f"    {meta_name}: 完成 (训练时间 {train_time:.2f}s)")


# ====================== 主程序 ======================
def main():
    datasets = {
        'telco': lambda: load_telco(r'C:\Users\AHS\Desktop\电信客户流失.xlsx'),
        'bank': lambda: load_bank(r'C:\Users\AHS\Desktop\Churn_Modelling.xlsx'),
        'breast_cancer': load_breast_cancer_data,
        'adult': load_adult_data,
        'california_housing': load_california_housing_data,
        'iris': load_iris_data,
        'wine': load_wine_data,
        'creditcard': load_creditcard_data,
        'ames_housing': load_ames_housing_data,
    }
    seeds = [42, 43, 44]
    all_results = []

    for name, loader in datasets.items():
        for seed in seeds:
            run_experiment(name, loader, seed, all_results)

    df = pd.DataFrame(all_results)
    df.to_csv('exp_results_detailed_phase2.csv', index=False)

    # 分类汇总
    if any(df['task_type'] == 'classification'):
        class_summary = df[df['task_type'] == 'classification'].groupby(
            ['dataset', 'meta_model']).agg({
            'test_acc': ['mean', 'std'],
            'test_f1_macro': ['mean', 'std'],
            'test_auc': ['mean', 'std'],
            'test_auc_macro': ['mean', 'std'],
            'test_auc_pr': ['mean', 'std'],
            'train_time': ['mean', 'std'],
            'gen_gap_auc': ['mean', 'std']
        }).round(4)
        class_summary.columns = ['_'.join(col).strip() for col in class_summary.columns.values]
        class_summary.reset_index(inplace=True)
        class_summary.to_csv('exp_summary_classification_phase2.csv', index=False)
        print("\n分类任务汇总已保存至 exp_summary_classification_phase2.csv")

    # 回归汇总
    if any(df['task_type'] == 'regression'):
        reg_summary = df[df['task_type'] == 'regression'].groupby(
            ['dataset', 'meta_model']).agg({
            'test_mse': ['mean', 'std'],
            'test_mae': ['mean', 'std'],
            'test_r2': ['mean', 'std'],
            'train_time': ['mean', 'std']
        }).round(4)
        reg_summary.columns = ['_'.join(col).strip() for col in reg_summary.columns.values]
        reg_summary.reset_index(inplace=True)
        reg_summary.to_csv('exp_summary_regression_phase2.csv', index=False)
        print("回归任务汇总已保存至 exp_summary_regression_phase2.csv")

    print("\n========== 所有实验完成 ==========")
    print("详细结果保存至 exp_results_detailed_phase2.csv")


if __name__ == "__main__":
    main()