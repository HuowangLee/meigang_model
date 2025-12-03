"""
特征工程模块 - 面向对象架构
针对不同预测目标提供专门的特征工程类

设计理念：
- 所有目标都使用所有不需要排除的特征（不进行特征分组）
- 每个目标会创建专门的冶金领域特征
- 保留分类特征的标注，使用LabelEncoder进行编码
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod
from config import CATEGORICAL_FEATURES


class BaseFeatureEngineer(ABC):
    """
    特征工程基类 - 提供通用特征工程方法
    
    注意：
    - 所有创建的特征都会被保留用于模型训练
    - 分类特征会被自动标记并编码
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.feature_importance = {}
        self.target_name = "base"
        
    @abstractmethod
    def create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        创建领域特定特征（抽象方法，由子类实现）
        子类需要实现针对特定预测目标的专业特征
        """
        pass
    
    def create_basic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        创建基础通用特征
        这些特征对所有预测目标都可能有用
        """
        df = df.copy()
        
        # 1. 铁水质量指标
        if all(col in df.columns for col in ['铁水C', '铁水Si', '铁水Mn', '铁水P', '铁水S']):
            df['铁水杂质总量'] = (df['铁水C'] + df['铁水Si'] + 
                                df['铁水Mn'] + df['铁水P'] + df['铁水S'])
        
        # 2. 材料比例
        if '金属料总量' in df.columns:
            if '氧气量' in df.columns:
                df['氧气利用率'] = df['氧气量'] / (df['金属料总量'] + 1e-6)
            if '铁矿石' in df.columns:
                df['铁矿石比例'] = df['铁矿石'] / (df['金属料总量'] + 1e-6)
        
        # 3. 白云石相关
        if all(col in df.columns for col in ['轻烧白云石', '生白云石']):
            df['白云石总量'] = df['轻烧白云石'] + df['生白云石']
            if '石灰' in df.columns:
                df['石灰白云石比'] = df['石灰'] / (df['白云石总量'] + 1e-6)
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        创建交互特征
        捕捉特征之间的相互作用
        """
        df = df.copy()
        
        # 枪位-氧气强度交互
        if all(col in df.columns for col in ['平均枪位', '氧气强度']):
            df['枪位氧气交互'] = df['平均枪位'] * df['氧气强度']
        
        # 碳氧反应强度
        if all(col in df.columns for col in ['碳负荷', '氧气强度']):
            df['碳氧反应强度'] = df['碳负荷'] * df['氧气强度']
        
        # 氧气吹炼强度
        if all(col in df.columns for col in ['氧气量', '平均枪位']):
            df['吹炼强度指标'] = df['氧气量'] / (df['平均枪位'] + 1e-6)
        
        return df
    
    def encode_categorical_features(self, X_train: pd.DataFrame, 
                                   X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        编码分类特征
        对训练集和测试集进行一致的编码
        """
        X_train_encoded = X_train.copy()
        X_test_encoded = X_test.copy()
        
        categorical_cols = [col for col in X_train.columns 
                           if col in CATEGORICAL_FEATURES]
        
        for col in categorical_cols:
            if col in X_train.columns:
                le = LabelEncoder()
                # 合并训练集和测试集的类别，确保编码一致性
                all_categories = pd.concat([X_train[col], X_test[col]]).unique()
                le.fit(all_categories)
                
                X_train_encoded[col] = le.transform(X_train[col])
                X_test_encoded[col] = le.transform(X_test[col])
                
                self.label_encoders[col] = le
        
        return X_train_encoded, X_test_encoded
    
    def handle_missing_and_inf(self, X_train: pd.DataFrame, 
                               X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        处理缺失值和无穷值
        """
        # 处理无穷值
        X_train = X_train.replace([np.inf, -np.inf], np.nan)
        X_test = X_test.replace([np.inf, -np.inf], np.nan)
        
        # 填充缺失值（使用训练集的中位数）
        fill_values = X_train.median()
        X_train = X_train.fillna(fill_values)
        X_test = X_test.fillna(fill_values)
        
        return X_train, X_test
    
    def process_features(self, X_train: pd.DataFrame, 
                        X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        完整的特征处理流程
        """
        print(f"\n{'='*80}")
        print(f"特征工程处理 - 目标: {self.target_name}")
        print("="*80)
        
        # 1. 创建基础特征
        print("\n[1/5] 创建基础通用特征...")
        X_train = self.create_basic_features(X_train)
        X_test = self.create_basic_features(X_test)
        print(f"    当前特征数量: {X_train.shape[1]}")
        
        # 2. 创建交互特征
        print("\n[2/5] 创建交互特征...")
        X_train = self.create_interaction_features(X_train)
        X_test = self.create_interaction_features(X_test)
        print(f"    当前特征数量: {X_train.shape[1]}")
        
        # 3. 创建领域特定特征
        print(f"\n[3/5] 创建 {self.target_name} 专用特征...")
        X_train = self.create_domain_features(X_train)
        X_test = self.create_domain_features(X_test)
        print(f"    当前特征数量: {X_train.shape[1]}")
        
        # 4. 编码分类特征
        print("\n[4/5] 编码分类特征...")
        X_train_processed, X_test_processed = self.encode_categorical_features(
            X_train, X_test
        )
        
        # 5. 处理异常值
        print("\n[5/5] 处理缺失值和无穷值...")
        X_train_processed, X_test_processed = self.handle_missing_and_inf(
            X_train_processed, X_test_processed
        )
        
        print(f"\n✓ 特征工程完成!")
        print(f"  训练集形状: {X_train_processed.shape}")
        print(f"  测试集形状: {X_test_processed.shape}")
        print("="*80)
        
        return X_train_processed, X_test_processed
    
    def get_feature_names(self, X: pd.DataFrame) -> List[str]:
        """获取特征名称列表"""
        return X.columns.tolist()


class CarbonFeatureEngineer(BaseFeatureEngineer):
    """
    碳含量(C%)预测专用特征工程
    重点关注：碳氧反应、脱碳过程、氧气吹炼强度
    """
    
    def __init__(self):
        super().__init__()
        self.target_name = "C%"
    
    def create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建碳含量预测专用特征"""
        df = df.copy()
        
        # 1. 碳负荷相关特征
        if '碳负荷' in df.columns:
            # 碳负荷密度（单位金属料的碳负荷）
            if '金属料总量' in df.columns:
                df['碳负荷密度'] = df['碳负荷'] / (df['金属料总量'] + 1e-6)
            
            # 碳氧比（碳负荷与氧气量的比值）
            if '氧气量' in df.columns:
                df['碳氧比'] = df['碳负荷'] / (df['氧气量'] + 1e-6)
        
        # 2. 氧气脱碳效率
        if all(col in df.columns for col in ['氧气量', '氧气强度']):
            df['脱碳氧气效率'] = df['氧气量'] * df['氧气强度']
            
            # 考虑枪位影响的脱碳效率
            if '平均枪位' in df.columns:
                df['枪位调整脱碳效率'] = df['脱碳氧气效率'] / (df['平均枪位'] + 1e-6)
        
        # 3. 铁水碳含量的影响
        if '铁水C' in df.columns:
            # 铁水碳贡献度
            if '铁水重量' in df.columns:
                df['铁水碳贡献'] = df['铁水C'] * df['铁水重量']
                
                # 单位氧气的脱碳量
                if '氧气量' in df.columns:
                    df['单位氧气脱碳量'] = df['铁水碳贡献'] / (df['氧气量'] + 1e-6)
        
        # 4. 温度对脱碳的影响
        if all(col in df.columns for col in ['铁水温度', '氧气强度']):
            df['温度脱碳交互'] = df['铁水温度'] * df['氧气强度']
        
        # 5. 造渣对脱碳的影响
        if all(col in df.columns for col in ['石灰', '碳负荷']):
            df['造渣脱碳比'] = df['石灰'] / (df['碳负荷'] + 1e-6)
        
        # 6. 吹炼时间估计（基于氧气量和强度）
        if all(col in df.columns for col in ['氧气量', '氧气强度']):
            df['估计吹炼时间'] = df['氧气量'] / (df['氧气强度'] + 1e-6)
            
            # 单位时间脱碳速率
            if '碳负荷' in df.columns:
                df['脱碳速率'] = df['碳负荷'] / (df['估计吹炼时间'] + 1e-6)
        
        return df


class OxygenFeatureEngineer(BaseFeatureEngineer):
    """
    定氧(定O)预测专用特征工程
    重点关注：氧气供应、脱氧剂、氧化还原反应
    """
    
    def __init__(self):
        super().__init__()
        self.target_name = "定O"
    
    def create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建定氧预测专用特征"""
        df = df.copy()
        
        # 1. 氧气供应特征
        if '氧气量' in df.columns:
            # 单位金属料氧气量
            if '金属料总量' in df.columns:
                df['单位金属料氧气'] = df['氧气量'] / (df['金属料总量'] + 1e-6)
            
            # 氧气过量系数（氧气量与理论需求的比值）
            if all(col in df.columns for col in ['碳负荷', '硅负荷', '锰负荷']):
                # 理论耗氧量估计（简化）
                df['理论耗氧'] = df['碳负荷'] * 2 + df['硅负荷'] * 2 + df['锰负荷']
                df['氧气过量系数'] = df['氧气量'] / (df['理论耗氧'] + 1e-6)
        
        # 2. 脱氧剂特征
        if all(col in df.columns for col in ['硅负荷', '锰负荷']):
            # 脱氧剂总量
            df['脱氧剂总量'] = df['硅负荷'] + df['锰负荷']
            
            # 硅锰比
            df['硅锰比'] = df['硅负荷'] / (df['锰负荷'] + 1e-6)
            
            # 脱氧剂密度
            if '金属料总量' in df.columns:
                df['脱氧剂密度'] = df['脱氧剂总量'] / (df['金属料总量'] + 1e-6)
        
        # 3. 脱氧能力指标
        if all(col in df.columns for col in ['脱氧剂总量', '氧气量']):
            df['脱氧能力指标'] = df['脱氧剂总量'] / (df['氧气量'] + 1e-6)
        
        # 4. 铁矿石的氧化作用
        if all(col in df.columns for col in ['铁矿石', '金属料总量']):
            df['铁矿石氧化度'] = df['铁矿石'] / (df['金属料总量'] + 1e-6)
            
            # 铁矿石与脱氧剂的平衡
            if '脱氧剂总量' in df.columns:
                df['氧化脱氧平衡'] = df['铁矿石'] / (df['脱氧剂总量'] + 1e-6)
        
        # 5. 温度对溶解氧的影响
        if '铁水温度' in df.columns:
            # 温度修正的氧气供应
            if '氧气量' in df.columns:
                df['温度修正氧气'] = df['氧气量'] * (df['铁水温度'] / 1400)  # 归一化到1400°C
        
        # 6. 碳氧平衡
        if all(col in df.columns for col in ['碳负荷', '氧气量']):
            df['碳消耗氧'] = df['碳负荷'] * 2  # C需要2倍氧气
            df['剩余氧气'] = df['氧气量'] - df['碳消耗氧']
        
        return df


class PhosphorusFeatureEngineer(BaseFeatureEngineer):
    """
    磷含量(P%)预测专用特征工程
    重点关注：碱度、造渣、脱磷条件
    """
    
    def __init__(self):
        super().__init__()
        self.target_name = "P%"
    
    def create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建磷含量预测专用特征"""
        df = df.copy()
        
        # 1. 碱度相关特征（脱磷的关键）
        if all(col in df.columns for col in ['石灰', '造渣料总量']):
            # 石灰比例
            df['石灰比例'] = df['石灰'] / (df['造渣料总量'] + 1e-6)
            
            # 石灰密度（单位金属料）
            if '金属料总量' in df.columns:
                df['石灰密度'] = df['石灰'] / (df['金属料总量'] + 1e-6)
        
        # 2. 脱磷能力指标
        if all(col in df.columns for col in ['石灰', '磷负荷']):
            # 石灰磷负荷比（关键脱磷指标）
            df['石灰磷负荷比'] = df['石灰'] / (df['磷负荷'] + 1e-6)
            
            # 脱磷潜力
            df['脱磷潜力'] = df['石灰'] * 10 - df['磷负荷']  # 经验公式
        
        # 3. 白云石对脱磷的影响
        if '白云石总量' in df.columns:
            # 白云石比例
            if '造渣料总量' in df.columns:
                df['白云石比例'] = df['白云石总量'] / (df['造渣料总量'] + 1e-6)
            
            # 白云石磷负荷比
            if '磷负荷' in df.columns:
                df['白云石磷负荷比'] = df['白云石总量'] / (df['磷负荷'] + 1e-6)
        
        # 4. 综合碱性氧化物
        if all(col in df.columns for col in ['石灰', '白云石总量']):
            df['碱性氧化物总量'] = df['石灰'] + df['白云石总量']
            
            # 碱性氧化物密度
            if '金属料总量' in df.columns:
                df['碱性氧化物密度'] = df['碱性氧化物总量'] / (df['金属料总量'] + 1e-6)
            
            # 碱性氧化物与磷负荷比
            if '磷负荷' in df.columns:
                df['碱性物磷负荷比'] = df['碱性氧化物总量'] / (df['磷负荷'] + 1e-6)
        
        # 5. 铁水磷含量影响
        if '铁水P' in df.columns:
            # 铁水磷贡献
            if '铁水重量' in df.columns:
                df['铁水磷贡献'] = df['铁水P'] * df['铁水重量']
                
                # 单位石灰脱磷量
                if '石灰' in df.columns:
                    df['单位石灰脱磷量'] = df['铁水磷贡献'] / (df['石灰'] + 1e-6)
        
        # 6. 温度对脱磷的影响（低温有利于脱磷）
        if '铁水温度' in df.columns:
            # 温度脱磷适应度（温度越低越有利于脱磷）
            df['脱磷温度适应度'] = 1 / (df['铁水温度'] / 1300 + 0.1)
            
            # 温度碱度综合指标
            if '石灰' in df.columns:
                df['温度碱度综合'] = df['石灰'] * df['脱磷温度适应度']
        
        # 7. 氧气对脱磷的影响（氧化气氛有利于脱磷）
        if all(col in df.columns for col in ['氧气强度', '石灰']):
            df['氧化脱磷指标'] = df['氧气强度'] * df['石灰']
        
        # 8. 渣量对脱磷的影响
        if all(col in df.columns for col in ['造渣料总量', '金属料总量']):
            df['渣金比'] = df['造渣料总量'] / (df['金属料总量'] + 1e-6)
            
            # 渣量脱磷效率
            if '磷负荷' in df.columns:
                df['渣量脱磷效率'] = df['造渣料总量'] / (df['磷负荷'] + 1e-6)
        
        return df


class TemperatureFeatureEngineer(BaseFeatureEngineer):
    """
    熔池温度预测专用特征工程
    重点关注：热量平衡、铁水温度、冷却物料
    """
    
    def __init__(self):
        super().__init__()
        self.target_name = "熔池温度"
    
    def create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建熔池温度预测专用特征"""
        df = df.copy()
        
        # 1. 热量输入特征
        if all(col in df.columns for col in ['铁水温度', '铁水重量']):
            # 铁水热量（温度×质量）
            df['铁水热量'] = df['铁水温度'] * df['铁水重量']
            
            # 单位质量铁水热量
            if '金属料总量' in df.columns:
                df['单位质量铁水热量'] = df['铁水热量'] / (df['金属料总量'] + 1e-6)
        
        # 2. 冷却效应
        if '废钢重量' in df.columns:
            # 废钢冷却系数
            if '金属料总量' in df.columns:
                df['废钢冷却系数'] = df['废钢重量'] / (df['金属料总量'] + 1e-6)
            
            # 铁水废钢比（热量对比）
            if '铁水重量' in df.columns:
                df['铁水废钢比'] = df['铁水重量'] / (df['废钢重量'] + 1e-6)
        
        # 3. 热量平衡指标
        if all(col in df.columns for col in ['铁水热量', '废钢重量']):
            # 热量平衡（铁水热量 vs 废钢冷却）
            df['热量平衡指标'] = df['铁水热量'] / (df['废钢重量'] + 1e-6)
            
            # 废钢热量不足量
            df['热量不足量'] = df['废钢重量'] * 300 - df['铁水热量'] * 0.15  # 经验公式
        
        # 4. 铁矿石冷却效应
        if '铁矿石' in df.columns:
            # 铁矿石冷却强度
            if '金属料总量' in df.columns:
                df['铁矿石冷却强度'] = df['铁矿石'] / (df['金属料总量'] + 1e-6)
            
            # 总冷却物料
            if '废钢重量' in df.columns:
                df['总冷却物料'] = df['废钢重量'] + df['铁矿石']
                
                # 总冷却效应
                if '铁水热量' in df.columns:
                    df['总冷却效应'] = df['总冷却物料'] / (df['铁水热量'] + 1e-6)
        
        # 5. 氧化反应放热
        if all(col in df.columns for col in ['碳负荷', '硅负荷', '锰负荷']):
            # 氧化放热总量（简化模型：C, Si, Mn氧化放热）
            df['氧化放热量'] = df['碳负荷'] * 8 + df['硅负荷'] * 7 + df['锰负荷'] * 1.5
            
            # 单位质量氧化放热
            if '金属料总量' in df.columns:
                df['单位氧化放热'] = df['氧化放热量'] / (df['金属料总量'] + 1e-6)
        
        # 6. 综合热量指标
        if all(col in df.columns for col in ['铁水热量', '氧化放热量', '总冷却物料']):
            # 净热量（热量输入 - 冷却损失）
            df['净热量'] = df['铁水热量'] + df['氧化放热量'] - df['总冷却物料'] * 300
            
            # 净热量密度
            if '金属料总量' in df.columns:
                df['净热量密度'] = df['净热量'] / (df['金属料总量'] + 1e-6)
        
        # 7. 吹炼热量效应
        if '氧气量' in df.columns:
            # 氧气带来的热效应
            df['氧气热效应'] = df['氧气量'] * 0.3  # 氧气预热效应
            
            # 氧气强度对温度的影响
            if '氧气强度' in df.columns:
                df['氧气强度热效应'] = df['氧气强度'] * df['氧气量']
        
        # 8. 造渣料吸热
        if '造渣料总量' in df.columns:
            # 造渣料吸热量
            df['造渣吸热'] = df['造渣料总量'] * 2  # 简化模型
            
            # 造渣料吸热密度
            if '金属料总量' in df.columns:
                df['造渣吸热密度'] = df['造渣吸热'] / (df['金属料总量'] + 1e-6)
        
        # 9. 温度修正系数
        if all(col in df.columns for col in ['铁水温度', '废钢比']):
            # 温度-废钢比综合指标
            df['温度废钢综合'] = df['铁水温度'] * (1 - df['废钢比'])
            
            # 温度提升潜力
            df['温度提升潜力'] = df['铁水温度'] - 1300  # 相对于基准温度的偏差
        
        return df


class FeatureEngineerFactory:
    """
    特征工程工厂类
    根据预测目标返回相应的特征工程器
    """
    
    @staticmethod
    def create_engineer(target: str) -> BaseFeatureEngineer:
        """
        创建特定目标的特征工程器
        
        Args:
            target: 预测目标名称 ('C%', '定O', 'P%', '熔池温度')
        
        Returns:
            对应的特征工程器实例
        """
        engineer_map = {
            'C%': CarbonFeatureEngineer,
            '定O': OxygenFeatureEngineer,
            'P%': PhosphorusFeatureEngineer,
            '熔池温度': TemperatureFeatureEngineer
        }
        
        engineer_class = engineer_map.get(target)
        
        if engineer_class is None:
            print(f"警告: 未找到目标 '{target}' 的专用特征工程器，使用基础特征工程器")
            # 创建一个使用基础特征的通用工程器
            class GenericFeatureEngineer(BaseFeatureEngineer):
                def __init__(self):
                    super().__init__()
                    self.target_name = target
                
                def create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
                    # 只返回df，不创建额外的专门特征
                    return df
            
            return GenericFeatureEngineer()
        
        return engineer_class()
    
    @staticmethod
    def get_available_targets() -> List[str]:
        """返回所有支持的预测目标列表"""
        return ['C%', '定O', 'P%', '熔池温度']


# 向后兼容：保留旧的FeatureEngineer类接口
class FeatureEngineer(BaseFeatureEngineer):
    """
    通用特征工程类（向后兼容）
    建议使用 FeatureEngineerFactory.create_engineer() 来创建特定目标的工程器
    
    注意：此类会创建所有目标的专门特征，特征数量较多
    """
    
    def __init__(self):
        super().__init__()
        self.target_name = "通用"
    
    def create_domain_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建所有领域特征（兼容旧接口）"""
        # 组合所有专门工程器的特征
        engineers = [
            CarbonFeatureEngineer(),
            OxygenFeatureEngineer(),
            PhosphorusFeatureEngineer(),
            TemperatureFeatureEngineer()
        ]
        
        for engineer in engineers:
            df = engineer.create_domain_features(df)
        
        return df
