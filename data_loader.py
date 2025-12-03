"""
数据加载模块
"""
import pandas as pd
import numpy as np
from typing import Tuple, List
from config import *


class DataLoader:
    """数据加载器"""
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self) -> pd.DataFrame:
        """加载数据"""
        print(f"正在加载数据: {self.file_path}")
        self.data = pd.read_csv(self.file_path)
        print(f"数据加载完成，形状: {self.data.shape}")
        
        # 按炉次号升序排列
        if '炉次号' in self.data.columns:
            print("正在按炉次号升序排列...")
            self.data = self.data.sort_values('炉次号', ascending=True).reset_index(drop=True)
            print(f"排序完成")
        
        # 过滤标签值为0的样本
        original_count = len(self.data)
        print("\n正在过滤标签值为0的样本...")
        for target in TARGET_COLUMNS:
            if target in self.data.columns:
                zero_count = (self.data[target] == 0).sum()
                if zero_count > 0:
                    print(f"  {target}: 发现 {zero_count} 个零值样本")
                    self.data = self.data[self.data[target] != 0]
        
        filtered_count = original_count - len(self.data)
        if filtered_count > 0:
            print(f"过滤完成: 删除了 {filtered_count} 个样本 ({filtered_count/original_count*100:.2f}%)")
            print(f"剩余样本数: {len(self.data)}")
            self.data = self.data.reset_index(drop=True)
        else:
            print("无需过滤，所有样本的标签值都非零")
        
        return self.data
    
    def check_data_quality(self):
        """检查数据质量"""
        print("\n" + "="*80)
        print("数据质量检查")
        print("="*80)
        
        # 缺失值检查
        missing = self.data.isnull().sum()
        if missing.sum() > 0:
            print("\n缺失值统计:")
            print(missing[missing > 0])
        else:
            print("\n✓ 无缺失值")
        
        # 目标变量统计
        print("\n目标变量统计:")
        for target in TARGET_COLUMNS:
            print(f"\n{target}:")
            print(f"  均值: {self.data[target].mean():.4f}")
            print(f"  标准差: {self.data[target].std():.4f}")
            print(f"  最小值: {self.data[target].min():.4f}")
            print(f"  最大值: {self.data[target].max():.4f}")
            print(f"  零值数量: {(self.data[target] == 0).sum()}")
    
    def prepare_features(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """准备特征和目标变量"""
        # 获取所有特征列
        feature_cols = [col for col in self.data.columns 
                       if col not in EXCLUDE_FEATURES]
        
        X = self.data[feature_cols].copy()
        y = self.data[TARGET_COLUMNS].copy()
        
        print(f"\n特征数量: {len(feature_cols)}")
        print(f"样本数量: {len(X)}")
        print(f"目标变量: {TARGET_COLUMNS}")
        
        return X, y
    
    def split_data(self, test_size: float = TEST_SIZE, 
                   random_state: int = RANDOM_STATE):
        """划分训练集和测试集（按炉次号顺序，炉次号大的作为测试集）"""
        X, y = self.prepare_features()
        
        # 按炉次号顺序划分（已在load_data中排序）
        # 炉次号小的（前面的数据）作为训练集，炉次号大的（后面的数据）作为测试集
        split_idx = int(len(X) * (1 - test_size))
        
        self.X_train = X.iloc[:split_idx].copy()
        self.X_test = X.iloc[split_idx:].copy()
        self.y_train = y.iloc[:split_idx].copy()
        self.y_test = y.iloc[split_idx:].copy()
        
        # 获取炉次号范围（如果存在）
        if '炉次号' in self.data.columns:
            train_furnace_range = (
                self.data.iloc[:split_idx]['炉次号'].min(),
                self.data.iloc[:split_idx]['炉次号'].max()
            )
            test_furnace_range = (
                self.data.iloc[split_idx:]['炉次号'].min(),
                self.data.iloc[split_idx:]['炉次号'].max()
            )
            print(f"\n训练集炉次号范围: {train_furnace_range[0]} ~ {train_furnace_range[1]}")
            print(f"测试集炉次号范围: {test_furnace_range[0]} ~ {test_furnace_range[1]}")
        
        print(f"\n训练集大小: {len(self.X_train)}")
        print(f"测试集大小: {len(self.X_test)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_feature_types(self) -> dict:
        """获取特征类型信息"""
        feature_cols = [col for col in self.data.columns 
                       if col not in EXCLUDE_FEATURES]
        
        categorical_features = [col for col in feature_cols 
                               if col in CATEGORICAL_FEATURES]
        numerical_features = [col for col in feature_cols 
                             if col not in CATEGORICAL_FEATURES]
        
        return {
            'categorical': categorical_features,
            'numerical': numerical_features,
            'all': feature_cols
        }

