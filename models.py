"""
模型训练模块（带超参数搜索）
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import joblib
import os
import json
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from config import *


def calculate_sample_weights(y_train: pd.Series, target: str) -> np.ndarray:
    """
    根据目标值计算样本权重，为极端值样本分配更高的权重
    
    Args:
        y_train: 训练集目标变量
        target: 目标变量名称（用于日志输出）
        
    Returns:
        样本权重数组
    """
    if not EXTREME_VALUE_WEIGHTING_ENABLED:
        # 如果未启用极端值加权，返回全1权重
        return np.ones(len(y_train))
    
    print(f"\n{'='*80}")
    print(f"计算极端值样本权重 - 目标: {target}")
    print("="*80)
    print(f"方法: {EXTREME_VALUE_METHOD}")
    
    # 初始化权重数组
    weights = np.ones(len(y_train)) * NORMAL_VALUE_WEIGHT
    
    if EXTREME_VALUE_METHOD == 'percentile':
        # 基于百分位数的方法
        lower_threshold = np.percentile(y_train, EXTREME_VALUE_PERCENTILE_LOWER)
        upper_threshold = np.percentile(y_train, EXTREME_VALUE_PERCENTILE_UPPER)
        
        # 标记极端值
        is_extreme = (y_train <= lower_threshold) | (y_train >= upper_threshold)
        
        print(f"下极值阈值 ({EXTREME_VALUE_PERCENTILE_LOWER}%分位数): {lower_threshold:.4f}")
        print(f"上极值阈值 ({EXTREME_VALUE_PERCENTILE_UPPER}%分位数): {upper_threshold:.4f}")
        
    elif EXTREME_VALUE_METHOD == 'std':
        # 基于标准差的方法
        mean_val = y_train.mean()
        std_val = y_train.std()
        lower_threshold = mean_val - EXTREME_VALUE_STD_N * std_val
        upper_threshold = mean_val + EXTREME_VALUE_STD_N * std_val
        
        # 标记极端值
        is_extreme = (y_train <= lower_threshold) | (y_train >= upper_threshold)
        
        print(f"均值: {mean_val:.4f}")
        print(f"标准差: {std_val:.4f}")
        print(f"下极值阈值 (均值 - {EXTREME_VALUE_STD_N}*标准差): {lower_threshold:.4f}")
        print(f"上极值阈值 (均值 + {EXTREME_VALUE_STD_N}*标准差): {upper_threshold:.4f}")
        
    else:
        raise ValueError(f"不支持的极端值定义方法: {EXTREME_VALUE_METHOD}")
    
    # 为极端值样本分配更高权重
    weights[is_extreme] = EXTREME_VALUE_WEIGHT
    
    # 统计信息
    n_extreme = is_extreme.sum()
    n_normal = len(y_train) - n_extreme
    extreme_ratio = n_extreme / len(y_train) * 100
    
    print(f"\n样本统计:")
    print(f"  普通样本: {n_normal} ({100-extreme_ratio:.2f}%) - 权重: {NORMAL_VALUE_WEIGHT}")
    print(f"  极端值样本: {n_extreme} ({extreme_ratio:.2f}%) - 权重: {EXTREME_VALUE_WEIGHT}")
    print(f"  权重比: {EXTREME_VALUE_WEIGHT/NORMAL_VALUE_WEIGHT:.2f}:1")
    
    # 显示目标值范围
    print(f"\n目标值范围:")
    print(f"  全部样本: [{y_train.min():.4f}, {y_train.max():.4f}]")
    if n_extreme > 0:
        extreme_values = y_train[is_extreme]
        print(f"  极端值样本: [{extreme_values.min():.4f}, {extreme_values.max():.4f}]")
    if n_normal > 0:
        normal_values = y_train[~is_extreme]
        print(f"  普通样本: [{normal_values.min():.4f}, {normal_values.max():.4f}]")
    
    return weights


class ModelTrainer:
    """模型训练器基类（带超参数搜索）"""
    
    def __init__(self, model_name: str, target_column: str):
        self.model_name = model_name
        self.target_column = target_column
        self.model = None
        self.best_params = None
        self.search_results = None
        self.predictions = None
        self.metrics = {}
        self.sample_weights = None  # 存储样本权重
        
    def train_with_hyperparameter_search(self, X_train: pd.DataFrame, 
                                        y_train: pd.Series,
                                        param_grid: Dict,
                                        fixed_params: Dict = None,
                                        sample_weight: np.ndarray = None):
        """使用超参数搜索训练模型"""
        raise NotImplementedError
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
             params: Dict = None, sample_weight: np.ndarray = None):
        """使用指定参数训练模型"""
        raise NotImplementedError
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """预测"""
        if self.model is None:
            raise ValueError("模型未训练")
        return self.model.predict(X)
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series, 
                 use_cached_predictions: bool = False) -> Dict[str, float]:
        """评估模型
        
        Args:
            X_test: 测试集特征
            y_test: 测试集标签
            use_cached_predictions: 如果为True，使用已缓存的predictions，不重新预测
                                   （用于残差学习中，避免覆盖已加上baseline的预测值）
        """
        if use_cached_predictions and self.predictions is not None:
            y_pred = self.predictions
        else:
            y_pred = self.predict(X_test)
            self.predictions = y_pred
        
        # 计算评估指标
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # 计算MAPE（平均绝对百分比误差）
        mask = y_test != 0
        if mask.sum() > 0:
            mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100
        else:
            mape = np.nan
        
        self.metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape
        }
        
        return self.metrics
    
    def save_model(self, save_dir: str):
        """保存模型"""
        if self.model is None:
            raise ValueError("模型未训练")
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存模型
        model_filename = f"{self.model_name}_{self.target_column}_model.pkl"
        model_filepath = os.path.join(save_dir, model_filename)
        joblib.dump(self.model, model_filepath)
        
        # 保存最优参数
        if self.best_params:
            params_filename = f"{self.model_name}_{self.target_column}_params.json"
            params_filepath = os.path.join(save_dir, params_filename)
            with open(params_filepath, 'w', encoding='utf-8') as f:
                json.dump(self.best_params, f, indent=4, ensure_ascii=False)
        
        print(f"  模型已保存: {model_filepath}")
    
    def load_model(self, filepath: str):
        """加载模型"""
        self.model = joblib.load(filepath)


class XGBoostTrainer(ModelTrainer):
    """XGBoost模型训练器"""
    
    def __init__(self, target_column: str):
        super().__init__("XGBoost", target_column)
        
    def train_with_hyperparameter_search(self, X_train: pd.DataFrame, 
                                        y_train: pd.Series,
                                        param_grid: Dict = None,
                                        fixed_params: Dict = None,
                                        sample_weight: np.ndarray = None):
        """使用超参数搜索训练XGBoost模型"""
        print(f"\n[{self.model_name}] 开始超参数搜索 - 目标: {self.target_column}")
        
        param_grid = param_grid or XGBOOST_PARAM_GRID
        fixed_params = fixed_params or XGBOOST_FIXED_PARAMS
        
        # 保存样本权重
        self.sample_weights = sample_weight
        
        base_model = xgb.XGBRegressor(**fixed_params)
        
        if USE_GRID_SEARCH:
            search = GridSearchCV(
                base_model, param_grid, 
                cv=CV_SPLITS, scoring=SCORING, 
                n_jobs=-1, verbose=1
            )
        else:
            search = RandomizedSearchCV(
                base_model, param_grid, 
                n_iter=N_ITER, cv=CV_SPLITS, scoring=SCORING,
                n_jobs=-1, verbose=1, random_state=RANDOM_STATE
            )
        
        # 在fit时传入样本权重
        fit_params = {}
        if sample_weight is not None:
            fit_params['sample_weight'] = sample_weight
            print(f"  使用样本权重进行训练")
        
        search.fit(X_train, y_train, **fit_params)
        
        self.model = search.best_estimator_
        self.best_params = search.best_params_
        self.search_results = {
            'best_score': -search.best_score_,  # 转为正数MAE
            'cv_results': search.cv_results_
        }
        
        print(f"  ✓ 最优MAE: {-search.best_score_:.4f}")
        print(f"  ✓ 最优参数: {self.best_params}")
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
             params: Dict = None, sample_weight: np.ndarray = None):
        """使用指定参数训练模型"""
        if params is None:
            params = {**XGBOOST_FIXED_PARAMS}
        
        self.sample_weights = sample_weight
        self.model = xgb.XGBRegressor(**params)
        self.model.fit(X_train, y_train, sample_weight=sample_weight)
        self.best_params = params


class LightGBMTrainer(ModelTrainer):
    """LightGBM模型训练器"""
    
    def __init__(self, target_column: str):
        super().__init__("LightGBM", target_column)
        
    def train_with_hyperparameter_search(self, X_train: pd.DataFrame, 
                                        y_train: pd.Series,
                                        param_grid: Dict = None,
                                        fixed_params: Dict = None,
                                        sample_weight: np.ndarray = None):
        """使用超参数搜索训练LightGBM模型"""
        print(f"\n[{self.model_name}] 开始超参数搜索 - 目标: {self.target_column}")
        
        param_grid = param_grid or LIGHTGBM_PARAM_GRID
        fixed_params = fixed_params or LIGHTGBM_FIXED_PARAMS
        
        # 保存样本权重
        self.sample_weights = sample_weight
        
        base_model = lgb.LGBMRegressor(**fixed_params)
        
        if USE_GRID_SEARCH:
            search = GridSearchCV(
                base_model, param_grid, 
                cv=CV_SPLITS, scoring=SCORING,
                n_jobs=-1, verbose=1
            )
        else:
            search = RandomizedSearchCV(
                base_model, param_grid, 
                n_iter=N_ITER, cv=CV_SPLITS, scoring=SCORING,
                n_jobs=-1, verbose=1, random_state=RANDOM_STATE
            )
        
        # 在fit时传入样本权重
        fit_params = {}
        if sample_weight is not None:
            fit_params['sample_weight'] = sample_weight
            print(f"  使用样本权重进行训练")
        
        search.fit(X_train, y_train, **fit_params)
        
        self.model = search.best_estimator_
        self.best_params = search.best_params_
        self.search_results = {
            'best_score': -search.best_score_,
            'cv_results': search.cv_results_
        }
        
        print(f"  ✓ 最优MAE: {-search.best_score_:.4f}")
        print(f"  ✓ 最优参数: {self.best_params}")
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
             params: Dict = None, sample_weight: np.ndarray = None):
        """使用指定参数训练模型"""
        if params is None:
            params = {**LIGHTGBM_FIXED_PARAMS}
        
        self.sample_weights = sample_weight
        self.model = lgb.LGBMRegressor(**params)
        self.model.fit(X_train, y_train, sample_weight=sample_weight)
        self.best_params = params


class CatBoostTrainer(ModelTrainer):
    """CatBoost模型训练器"""
    
    def __init__(self, target_column: str):
        super().__init__("CatBoost", target_column)
        
    def train_with_hyperparameter_search(self, X_train: pd.DataFrame, 
                                        y_train: pd.Series,
                                        param_grid: Dict = None,
                                        fixed_params: Dict = None,
                                        sample_weight: np.ndarray = None):
        """使用超参数搜索训练CatBoost模型"""
        print(f"\n[{self.model_name}] 开始超参数搜索 - 目标: {self.target_column}")
        
        param_grid = param_grid or CATBOOST_PARAM_GRID
        fixed_params = fixed_params or CATBOOST_FIXED_PARAMS
        
        # 保存样本权重
        self.sample_weights = sample_weight
        
        base_model = CatBoostRegressor(**fixed_params)
        
        if USE_GRID_SEARCH:
            search = GridSearchCV(
                base_model, param_grid, 
                cv=CV_SPLITS, scoring=SCORING,
                n_jobs=-1, verbose=1
            )
        else:
            search = RandomizedSearchCV(
                base_model, param_grid, 
                n_iter=N_ITER, cv=CV_SPLITS, scoring=SCORING,
                n_jobs=-1, verbose=1, random_state=RANDOM_STATE
            )
        
        # 在fit时传入样本权重
        fit_params = {}
        if sample_weight is not None:
            fit_params['sample_weight'] = sample_weight
            print(f"  使用样本权重进行训练")
        
        search.fit(X_train, y_train, **fit_params)
        
        self.model = search.best_estimator_
        self.best_params = search.best_params_
        self.search_results = {
            'best_score': -search.best_score_,
            'cv_results': search.cv_results_
        }
        
        print(f"  ✓ 最优MAE: {-search.best_score_:.4f}")
        print(f"  ✓ 最优参数: {self.best_params}")
        
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
             params: Dict = None, sample_weight: np.ndarray = None):
        """使用指定参数训练模型"""
        if params is None:
            params = {**CATBOOST_FIXED_PARAMS}
        
        self.sample_weights = sample_weight
        self.model = CatBoostRegressor(**params)
        self.model.fit(X_train, y_train, sample_weight=sample_weight)
        self.best_params = params


class BestModelSelector:
    """最优模型选择器"""
    
    def __init__(self, target_column: str):
        self.target_column = target_column
        self.trainers = {}
        self.best_trainer = None
        self.best_model_name = None
        self.comparison_results = {}
        
    def add_trainer(self, trainer: ModelTrainer):
        """添加训练器"""
        self.trainers[trainer.model_name] = trainer
    
    def train_all_with_search(self, X_train: pd.DataFrame, y_train: pd.Series,
                             sample_weight: np.ndarray = None):
        """训练所有模型并进行超参数搜索"""
        for trainer in self.trainers.values():
            trainer.train_with_hyperparameter_search(X_train, y_train, 
                                                    sample_weight=sample_weight)
    
    def select_best_model(self, X_test: pd.DataFrame, 
                         y_test: pd.Series,
                         use_cached_predictions: bool = False) -> Tuple[str, ModelTrainer, Dict]:
        """根据测试集MAE选择最优模型
        
        Args:
            X_test: 测试集特征
            y_test: 测试集标签
            use_cached_predictions: 如果为True，使用已缓存的predictions（用于残差学习）
        """
        print(f"\n{'='*80}")
        print(f"选择最优模型 - 目标: {self.target_column}")
        print("="*80)
        
        best_mae = float('inf')
        
        for name, trainer in self.trainers.items():
            # 如果使用缓存的预测值，且predictions已存在，则使用它
            # 否则重新预测
            if use_cached_predictions and trainer.predictions is not None:
                metrics = trainer.evaluate(X_test, y_test, use_cached_predictions=True)
            else:
                metrics = trainer.evaluate(X_test, y_test)
            self.comparison_results[name] = metrics
            
            print(f"\n{name}:")
            print(f"  MAE: {metrics['MAE']:.4f}")
            print(f"  RMSE: {metrics['RMSE']:.4f}")
            print(f"  R2: {metrics['R2']:.4f}")
            
            if metrics['MAE'] < best_mae:
                best_mae = metrics['MAE']
                self.best_trainer = trainer
                self.best_model_name = name
        
        print(f"\n✓ 最优模型: {self.best_model_name} (MAE: {best_mae:.4f})")
        
        return self.best_model_name, self.best_trainer, self.comparison_results

