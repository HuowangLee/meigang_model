"""
完整训练Pipeline（带超参数搜索）
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import time
from datetime import datetime
from data_loader import DataLoader
from feature_engineering import FeatureEngineerFactory
from models import XGBoostTrainer, LightGBMTrainer, CatBoostTrainer, BestModelSelector, calculate_sample_weights
from evaluator import ModelEvaluator
from baseline_models import calculate_baseline_predictions, BaselineModelFactory
from config import *

# 动态导入SMOTE（如果启用）
if SMOTE_ENABLED:
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        print("警告: 启用了SMOTE但未安装imbalanced-learn库")
        print("请运行: pip install imbalanced-learn")
        SMOTE_ENABLED = False


class SteelmakingPipeline:
    """转炉炼钢模型训练Pipeline（带超参数搜索和最优模型选择）"""
    
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.data_loader = DataLoader(data_path)
        self.evaluator = ModelEvaluator(CURRENT_RESULT_DIR)
        
        # 存储原始数据
        self.X_train_raw = None
        self.X_test_raw = None
        self.y_train = None
        self.y_test = None
        
        # 存储每个目标的特征工程器
        self.feature_engineers = {}
        
        # 存储每个目标的处理后数据
        self.processed_data = {}
        
        # 存储每个目标的最优模型选择器
        self.selectors = {}
        
        # 存储每个目标的最优模型信息
        self.best_models = {}
        
        # 训练时间记录
        self.training_time = {}
        
    def load_and_prepare_data(self):
        """加载和准备数据"""
        print("\n" + "="*80)
        print("STEP 1: 数据加载与准备")
        print("="*80)
        
        # 加载数据
        self.data_loader.load_data()
        
        # 检查数据质量
        self.data_loader.check_data_quality()
        
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = self.data_loader.split_data()
        
        return X_train, X_test, y_train, y_test
    
    def engineer_features_for_target(self, X_train: pd.DataFrame, 
                                    X_test: pd.DataFrame,
                                    target: str) -> tuple:
        """为特定目标进行特征工程"""
        # 使用工厂类为每个目标创建专用的特征工程器
        feature_engineer = FeatureEngineerFactory.create_engineer(target)
        self.feature_engineers[target] = feature_engineer
        
        # 处理特征（使用该目标专用的特征工程）
        X_train_processed, X_test_processed = feature_engineer.process_features(
            X_train, X_test
        )
        
        # 保存处理后的数据
        self.processed_data[target] = {
            'X_train': X_train_processed,
            'X_test': X_test_processed
        }
        
        return X_train_processed, X_test_processed
    
    def apply_smote(self, X_train: pd.DataFrame, y_train: pd.Series, 
                    target: str) -> tuple:
        """应用SMOTE算法处理训练集（如果启用）"""
        if not SMOTE_ENABLED:
            return X_train, y_train
        
        print(f"\n{'='*80}")
        print(f"应用SMOTE算法 - 目标: {target}")
        print("="*80)
        
        # 显示原始数据分布
        print(f"原始训练集样本数: {len(X_train)}")
        
        # 对于回归任务，需要先将目标变量分箱以应用SMOTE
        # 使用分位数分箱，将连续目标变量转换为离散类别
        n_bins = 5  # 分成5个类别
        y_binned = pd.qcut(y_train, q=n_bins, labels=False, duplicates='drop')
        
        # 显示分箱后的类别分布
        print(f"\n目标变量分箱后的类别分布:")
        bin_counts = pd.Series(y_binned).value_counts().sort_index()
        for bin_id, count in bin_counts.items():
            print(f"  类别 {bin_id}: {count} 样本 ({count/len(y_binned)*100:.1f}%)")
        
        try:
            # 创建SMOTE对象
            # 确保k_neighbors不超过最小类别的样本数
            min_samples = bin_counts.min()
            k_neighbors = min(SMOTE_K_NEIGHBORS, min_samples - 1)
            
            if k_neighbors < 1:
                print(f"\n警告: 最小类别样本数({min_samples})太少，无法应用SMOTE")
                print("跳过SMOTE处理，使用原始训练集")
                return X_train, y_train
            
            smote = SMOTE(
                sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                k_neighbors=k_neighbors,
                random_state=SMOTE_RANDOM_STATE
            )
            
            # 应用SMOTE
            print(f"\n正在应用SMOTE (k_neighbors={k_neighbors}, strategy={SMOTE_SAMPLING_STRATEGY})...")
            X_resampled, y_binned_resampled = smote.fit_resample(X_train, y_binned)
            
            # 对于回归任务，我们需要为新生成的样本分配合适的目标值
            # 策略：为每个合成样本分配其所在bin的平均值
            y_resampled = np.zeros(len(y_binned_resampled))
            
            # 计算每个bin的平均目标值
            bin_means = {}
            for bin_id in range(n_bins):
                mask = y_binned == bin_id
                if mask.sum() > 0:
                    bin_means[bin_id] = y_train[mask].mean()
            
            # 为重采样后的数据分配目标值
            for i, bin_id in enumerate(y_binned_resampled):
                if i < len(y_train):
                    # 原始样本，使用原始目标值
                    y_resampled[i] = y_train.iloc[i]
                else:
                    # 合成样本，使用所在bin的平均值并添加小扰动
                    y_resampled[i] = bin_means[bin_id] + np.random.normal(0, 0.01)
            
            # 转换为DataFrame和Series
            X_resampled = pd.DataFrame(X_resampled, columns=X_train.columns)
            y_resampled = pd.Series(y_resampled, name=y_train.name)
            
            # 显示重采样后的结果
            print(f"\nSMOTE处理完成:")
            print(f"  重采样后样本数: {len(X_resampled)} (增加了 {len(X_resampled) - len(X_train)} 样本)")
            print(f"  增长率: {(len(X_resampled) / len(X_train) - 1) * 100:.1f}%")
            
            # 显示重采样后的类别分布
            y_binned_resampled_counts = pd.Series(y_binned_resampled).value_counts().sort_index()
            print(f"\n重采样后的类别分布:")
            for bin_id, count in y_binned_resampled_counts.items():
                print(f"  类别 {bin_id}: {count} 样本 ({count/len(y_binned_resampled)*100:.1f}%)")
            
            return X_resampled, y_resampled
            
        except Exception as e:
            print(f"\n警告: SMOTE处理失败: {str(e)}")
            print("使用原始训练集继续训练")
            return X_train, y_train
    
    def check_residual_learning_enabled(self, target: str) -> Tuple[bool, Optional[Dict]]:
        """
        检查目标是否启用残差学习
        
        Returns:
            (enabled, config): 是否启用及配置信息
        """
        if not RESIDUAL_LEARNING_ENABLED:
            return False, None
        
        target_config = RESIDUAL_LEARNING_TARGETS.get(target, {})
        enabled = target_config.get('enabled', False)
        
        if enabled:
            # 检查是否支持残差学习
            supported_targets = BaselineModelFactory.get_supported_targets()
            if target not in supported_targets:
                print(f"  警告: 目标 '{target}' 不支持残差学习，将使用常规训练")
                return False, None
        
        return enabled, target_config if enabled else None
    
    def train_and_select_best_for_target(self, target: str, 
                                        X_train_raw: pd.DataFrame, 
                                        y_train: pd.Series,
                                        X_test_raw: pd.DataFrame,
                                        y_test: pd.Series):
        """为单个目标训练所有模型并选择最优"""
        print("\n" + "="*80)
        print(f"目标变量: {target}")
        print("="*80)
        
        # 检查是否启用残差学习
        use_residual, residual_config = self.check_residual_learning_enabled(target)
        
        if use_residual:
            print(f"\n✓ 残差学习已启用")
            print(f"  方法: {residual_config.get('baseline_method', 'physical_model')}")
            print(f"  Baseline特征: {len(residual_config.get('baseline_features', []))}个")
        
        # 创建目标文件夹
        target_dir = os.path.join(CURRENT_RESULT_DIR, target.replace('%', 'pct'))
        os.makedirs(target_dir, exist_ok=True)
        
        # 为当前目标进行特征工程
        X_train, X_test = self.engineer_features_for_target(
            X_train_raw, X_test_raw, target
        )
        
        # 残差学习：计算baseline并转换为残差预测任务
        train_baseline = None
        test_baseline = None
        y_train_original = y_train.copy()
        y_test_original = y_test.copy()
        
        if use_residual:
            baseline_features = residual_config.get('baseline_features', [])
            
            # 计算baseline预测（返回实际有效的特征列表）
            train_baseline, test_baseline, effective_features = calculate_baseline_predictions(
                X_train, X_test, y_train, target, baseline_features,
                save_dir=target_dir if residual_config.get('save_baseline', True) else None
            )
            
            # 转换为残差预测任务
            print(f"\n  转换为残差预测任务...")
            y_train = pd.Series(y_train.values - train_baseline, name=y_train.name, index=y_train.index)
            y_test = pd.Series(y_test.values - test_baseline, name=y_test.name, index=y_test.index)
            
            print(f"  残差统计:")
            print(f"    训练集 - 均值: {y_train.mean():.4f}, 标准差: {y_train.std():.4f}")
            print(f"    测试集 - 均值: {y_test.mean():.4f}, 标准差: {y_test.std():.4f}")
            
            # 只移除实际有效的baseline特征（系数非0的特征）
            effective_features_in_X = [f for f in effective_features if f in X_train.columns]
            if effective_features_in_X:
                print(f"  从训练特征中移除有效的baseline特征: {effective_features_in_X}")
                X_train = X_train.drop(columns=effective_features_in_X)
                X_test = X_test.drop(columns=effective_features_in_X)
            
            # 输出被保留的特征（系数为0的）
            kept_features = [f for f in baseline_features if f in X_train.columns and f not in effective_features]
            if kept_features:
                print(f"  保留在训练特征中的baseline特征（系数为0）: {kept_features}")
        
        # 应用SMOTE（如果启用）
        X_train, y_train = self.apply_smote(X_train, y_train, target)
        
        # 计算样本权重（如果启用极端值加权）
        sample_weights = calculate_sample_weights(y_train, target)
        
        # 保存特征列表
        feature_list_path = os.path.join(target_dir, 'feature_list.txt')
        with open(feature_list_path, 'w', encoding='utf-8') as f:
            f.write(f"目标变量: {target}\n")
            f.write(f"特征数量: {len(X_train.columns)}\n")
            f.write(f"训练样本数: {len(X_train)}\n")
            if use_residual:
                f.write(f"残差学习: 已启用\n")
                f.write(f"  - Baseline方法: {residual_config.get('baseline_method', 'physical_model')}\n")
                f.write(f"  - Baseline特征: {residual_config.get('baseline_features', [])}\n")
            else:
                f.write(f"残差学习: 未启用\n")
            if SMOTE_ENABLED:
                f.write(f"SMOTE: 已启用 (strategy={SMOTE_SAMPLING_STRATEGY}, k_neighbors={SMOTE_K_NEIGHBORS})\n")
            else:
                f.write(f"SMOTE: 未启用\n")
            if EXTREME_VALUE_WEIGHTING_ENABLED:
                f.write(f"极端值加权: 已启用 (method={EXTREME_VALUE_METHOD}, extreme_weight={EXTREME_VALUE_WEIGHT}, normal_weight={NORMAL_VALUE_WEIGHT})\n")
                if EXTREME_VALUE_METHOD == 'percentile':
                    f.write(f"  - 下极值阈值: {EXTREME_VALUE_PERCENTILE_LOWER}%分位数\n")
                    f.write(f"  - 上极值阈值: {EXTREME_VALUE_PERCENTILE_UPPER}%分位数\n")
                else:
                    f.write(f"  - 标准差倍数: {EXTREME_VALUE_STD_N}\n")
            else:
                f.write(f"极端值加权: 未启用\n")
            f.write("\n特征列表:\n")
            for i, feat in enumerate(X_train.columns, 1):
                f.write(f"{i}. {feat}\n")
        
        # 创建最优模型选择器
        selector = BestModelSelector(target)
        
        # 创建三个模型训练器
        xgb_trainer = XGBoostTrainer(target)
        lgb_trainer = LightGBMTrainer(target)
        cat_trainer = CatBoostTrainer(target)
        
        # 添加到选择器
        selector.add_trainer(xgb_trainer)
        selector.add_trainer(lgb_trainer)
        selector.add_trainer(cat_trainer)
        
        # 训练所有模型并进行超参数搜索（传入样本权重）
        print(f"\n开始超参数搜索和模型训练...")
        start_time = time.time()
        selector.train_all_with_search(X_train, y_train, sample_weight=sample_weights)
        training_time = time.time() - start_time
        
        self.training_time[target] = training_time
        print(f"\n训练完成，耗时: {training_time:.2f}秒 ({training_time/60:.2f}分钟)")
        
        # 选择最优模型（如果使用残差学习，需要将baseline加回）
        if use_residual:
            print(f"\n{'='*80}")
            print(f"恢复原始预测值 (Baseline + 残差)")
            print("="*80)
            print(f"  Baseline统计 - 均值: {test_baseline.mean():.4f}, 标准差: {test_baseline.std():.4f}")
            print(f"  原始标签统计 - 均值: {y_test_original.mean():.4f}, 标准差: {y_test_original.std():.4f}")
            
            # 将baseline加回到预测值
            for trainer_name, trainer in selector.trainers.items():
                # 重新预测残差
                residual_pred = trainer.predict(X_test)
                print(f"\n  {trainer_name}:")
                print(f"    残差预测 - 均值: {residual_pred.mean():.4f}, 标准差: {residual_pred.std():.4f}")
                
                # 加上baseline得到最终预测
                final_pred = residual_pred + test_baseline
                print(f"    最终预测 - 均值: {final_pred.mean():.4f}, 标准差: {final_pred.std():.4f}")
                
                # 更新预测值
                trainer.predictions = final_pred
                
                # 重新评估（使用原始y_test，使用缓存的predictions避免重新预测）
                trainer.evaluate(X_test, y_test_original, use_cached_predictions=True)
                print(f"    评估后 predictions - 均值: {trainer.predictions.mean():.4f} (确认未被覆盖)")
            
            # 重新选择最优模型（基于原始标签，使用缓存的predictions）
            best_model_name, best_trainer, comparison = selector.select_best_model(
                X_test, y_test_original, use_cached_predictions=True
            )
            
            print(f"\n  ✓ 已恢复为原始预测值进行评估")
        else:
            # 常规模式：直接选择最优模型
            best_model_name, best_trainer, comparison = selector.select_best_model(
                X_test, y_test
            )
        
        self.selectors[target] = selector
        self.best_models[target] = {
            'model_name': best_model_name,
            'trainer': best_trainer,
            'comparison': comparison,
            'use_residual': use_residual,
            'train_baseline': train_baseline,
            'test_baseline': test_baseline
        }
        
        # 保存最优模型
        print(f"\n保存最优模型...")
        best_trainer.save_model(target_dir)
        
        return selector
    
    def train_all_targets(self):
        """训练所有目标变量的模型"""
        print("\n" + "="*80)
        print("STEP 2: 针对性特征工程 + 模型训练")
        print("="*80)
        print(f"超参数搜索方法: {'GridSearchCV' if USE_GRID_SEARCH else 'RandomizedSearchCV'}")
        print(f"交叉验证折数: {CV_SPLITS}")
        print(f"评估指标: MAE")
        print(f"残差学习: {'已启用' if RESIDUAL_LEARNING_ENABLED else '未启用'}")
        if RESIDUAL_LEARNING_ENABLED:
            enabled_targets = [t for t, cfg in RESIDUAL_LEARNING_TARGETS.items() if cfg.get('enabled', False)]
            if enabled_targets:
                print(f"  - 启用目标: {enabled_targets}")
            else:
                print(f"  - 未配置任何目标")
        print(f"SMOTE: {'已启用' if SMOTE_ENABLED else '未启用'}")
        if SMOTE_ENABLED:
            print(f"  - 采样策略: {SMOTE_SAMPLING_STRATEGY}")
            print(f"  - K近邻数: {SMOTE_K_NEIGHBORS}")
        print(f"极端值加权: {'已启用' if EXTREME_VALUE_WEIGHTING_ENABLED else '未启用'}")
        if EXTREME_VALUE_WEIGHTING_ENABLED:
            print(f"  - 方法: {EXTREME_VALUE_METHOD}")
            if EXTREME_VALUE_METHOD == 'percentile':
                print(f"  - 下极值阈值: {EXTREME_VALUE_PERCENTILE_LOWER}%分位数")
                print(f"  - 上极值阈值: {EXTREME_VALUE_PERCENTILE_UPPER}%分位数")
            else:
                print(f"  - 标准差倍数: {EXTREME_VALUE_STD_N}")
            print(f"  - 极端值权重: {EXTREME_VALUE_WEIGHT}")
            print(f"  - 普通值权重: {NORMAL_VALUE_WEIGHT}")
        print("\n说明: 每个目标变量使用独立的特征工程策略")
        
        # 确定要训练的目标列表
        if TARGETS_TO_TRAIN is None:
            targets_to_train = TARGET_COLUMNS
            print(f"\n训练所有目标: {targets_to_train}")
        else:
            targets_to_train = TARGETS_TO_TRAIN
            print(f"\n只训练选定目标: {targets_to_train}")
            # 验证目标是否有效
            invalid_targets = [t for t in targets_to_train if t not in TARGET_COLUMNS]
            if invalid_targets:
                raise ValueError(f"无效的目标变量: {invalid_targets}. 有效选项: {TARGET_COLUMNS}")
        
        for target in targets_to_train:
            selector = self.train_and_select_best_for_target(
                target, 
                self.X_train_raw, 
                self.y_train[target],
                self.X_test_raw,
                self.y_test[target]
            )
    
    def generate_reports(self):
        """生成评估报告"""
        print("\n" + "="*80)
        print("STEP 3: 生成报告")
        print("="*80)
        
        # 生成详细报告（传入y_test用于容差统计）
        self.evaluator.generate_report(self.best_models, self.selectors, self.y_test)
        
        # 为每个目标生成预测对比图（使用对应的测试集）
        self.evaluator.plot_best_model_predictions_by_target(
            self.best_models, self.processed_data, self.y_test
        )
        
        # 特征重要性分析（每个目标使用自己的特征）
        self.evaluator.plot_feature_importance_by_target(
            self.best_models, self.processed_data
        )
        
        # 模型对比图
        self.evaluator.plot_model_comparison(self.selectors)
        
        print("\n✓ 所有报告已生成")
    
    def run(self):
        """运行完整Pipeline"""
        print("\n" + "="*80)
        print("转炉炼钢预测模型训练Pipeline")
        print(f"运行ID: {TIMESTAMP}")
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"结果目录: {CURRENT_RESULT_DIR}")
        print("="*80)
        
        total_start_time = time.time()
        
        try:
            # 1. 加载和准备数据
            self.X_train_raw, self.X_test_raw, self.y_train, self.y_test = self.load_and_prepare_data()
            
            # 2. 训练所有目标（包含针对性特征工程）
            self.train_all_targets()
            
            # 3. 生成报告
            self.generate_reports()
            
            total_time = time.time() - total_start_time
            
            print("\n" + "="*80)
            print("Pipeline执行完成")
            print("="*80)
            print(f"总耗时: {total_time:.2f}秒 ({total_time/60:.2f}分钟)")
            print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # 打印各目标最优模型和训练耗时
            print("\n" + "="*80)
            print("最优模型总结")
            print("="*80)
            
            trained_targets = list(self.best_models.keys())
            for target in trained_targets:
                best_info = self.best_models[target]
                best_mae = best_info['comparison'][best_info['model_name']]['MAE']
                print(f"\n{target}:")
                print(f"  最优模型: {best_info['model_name']}")
                print(f"  测试集MAE: {best_mae:.4f}")
                print(f"  训练耗时: {self.training_time[target]:.2f}秒")
            
            print(f"\n所有结果已保存到: {CURRENT_RESULT_DIR}")
            print(f"本次训练的目标: {trained_targets}")
            
            return True
            
        except Exception as e:
            print(f"\n❌ Pipeline执行失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return False

