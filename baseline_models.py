"""
基线模型模块（Baseline Models）
使用物理原理和经验公式计算预测基线值
用于残差学习（Residual Learning）
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import os
import json


class BaselineModel:
    """基线模型基类"""
    
    def __init__(self, target: str, baseline_features: List[str]):
        self.target = target
        self.baseline_features = baseline_features
        self.baseline_params = {}  # 存储模型参数
        self.effective_features = []  # 存储实际有效的特征（系数非0的）
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'BaselineModel':
        """
        训练基线模型（可选）
        某些基线模型可能需要从数据中学习参数
        """
        # 默认实现：不需要训练
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        使用基线模型进行预测
        """
        raise NotImplementedError
    
    def get_available_features(self, X: pd.DataFrame) -> List[str]:
        """
        获取数据中实际可用的baseline特征
        """
        available = [f for f in self.baseline_features if f in X.columns]
        missing = [f for f in self.baseline_features if f not in X.columns]
        
        if missing:
            print(f"    警告: 以下baseline特征不存在: {missing}")
        
        return available
    
    def get_effective_features(self) -> List[str]:
        """
        获取实际有效的baseline特征（系数非0的特征）
        子类应该在fit后更新self.effective_features
        """
        return self.effective_features


class CarbonBaselineModel(BaselineModel):
    """
    碳含量(C%)基线模型
    
    物理原理：
    - 碳含量主要受铁水碳含量和脱碳过程影响
    - 脱碳量与氧气量、吹炼强度相关
    - 基本关系：C_final ≈ C_initial - 脱碳量
    """
    
    def __init__(self, baseline_features: List[str]):
        super().__init__("C%", baseline_features)
        # 脱碳效率系数（将在fit中从数据学习）
        self.decarb_efficiency = 0.0001  # 默认值
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'CarbonBaselineModel':
        """
        从训练数据中学习脱碳效率系数
        """
        available_features = self.get_available_features(X)
        
        # 检查必需特征
        required = ['铁水C', '碳负荷', '氧气量', '金属料总量']
        if not all(f in available_features for f in required):
            print(f"    警告: C%基线模型缺少必需特征，使用默认参数")
            return self
        
        try:
            # 计算理论脱碳量
            carbon_input = X['铁水C'] * X['碳负荷']
            oxygen_factor = X['氧气量'] / (X['金属料总量'] + 1e-6)
            
            # 使用线性回归估计脱碳效率
            # 简化模型：C_final = C_initial - efficiency * oxygen_factor
            X_baseline = (carbon_input * oxygen_factor).values.reshape(-1, 1)
            
            # 估计系数（使用最小二乘法）
            decarb_amount = carbon_input - y * X['金属料总量']
            mask = (X_baseline.flatten() != 0) & (np.isfinite(decarb_amount))
            
            if mask.sum() > 10:  # 至少需要10个有效样本
                self.decarb_efficiency = np.mean(decarb_amount[mask] / X_baseline[mask].flatten())
                print(f"    ✓ 学习到的脱碳效率系数: {self.decarb_efficiency:.6f}")
                
                # 设置有效特征
                self.effective_features = ['铁水C', '碳负荷']
                if abs(self.decarb_efficiency) > 1e-6:
                    if '氧气量' in available_features:
                        self.effective_features.append('氧气量')
                    if '氧气强度' in available_features:
                        self.effective_features.append('氧气强度')
                    if '金属料总量' in available_features:
                        self.effective_features.append('金属料总量')
                    if '铁水重量' in available_features:
                        self.effective_features.append('铁水重量')
                
                print(f"    ✓ 实际有效的baseline特征: {self.effective_features}")
            else:
                print(f"    警告: 有效样本不足，使用默认脱碳效率")
                # 最基本的特征
                self.effective_features = ['铁水C', '碳负荷']
                
        except Exception as e:
            print(f"    警告: 学习脱碳效率失败: {e}")
            # 设置默认有效特征
            self.effective_features = ['铁水C', '碳负荷']
            
        return self
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测碳含量baseline
        
        经验公式：
        C_final ≈ (铁水C × 铁水重量 - 氧气脱碳量) / 金属料总量
        
        其中，氧气脱碳量 = 氧气量 × 脱碳效率 × 氧气强度修正
        """
        available_features = self.get_available_features(X)
        
        # 初始化baseline为平均值（兜底策略）
        baseline = np.full(len(X), 0.05)  # 典型终点碳含量
        
        try:
            if '铁水C' in available_features and '碳负荷' in available_features:
                # 初始碳含量
                carbon_input = X['铁水C'] * X['碳负荷']
                
                # 计算脱碳量
                decarb_amount = np.zeros(len(X))
                
                if '氧气量' in available_features:
                    decarb_amount = X['氧气量'] * self.decarb_efficiency
                    
                    # 考虑氧气强度的影响
                    if '氧气强度' in available_features:
                        decarb_amount *= (X['氧气强度'] / 3.5)  # 归一化到标准强度
                
                # 计算终点碳含量
                if '金属料总量' in available_features:
                    carbon_final = carbon_input - decarb_amount
                    baseline = carbon_final / (X['金属料总量'] + 1e-6)
                else:
                    baseline = X['铁水C'] - decarb_amount / 1000  # 近似值
                
                # 限制在合理范围内
                baseline = np.clip(baseline, 0.01, 1.0)
                
        except Exception as e:
            print(f"    警告: C%基线计算失败: {e}，使用默认值")
            
        return baseline


class PhosphorusBaselineModel(BaselineModel):
    """
    磷含量(P%)基线模型
    
    物理原理：
    - 磷主要通过碱性渣脱除
    - 脱磷效率与石灰用量、温度、碱度相关
    - 基本关系：P_final ≈ P_initial × (1 - 脱磷率)
    """
    
    def __init__(self, baseline_features: List[str]):
        super().__init__("P%", baseline_features)
        # 脱磷效率系数
        self.base_dephos_efficiency = 0.5  # 默认基础脱磷率50%
        self.lime_factor = 0.001  # 石灰脱磷系数（针对磷浓度%）
        self.intercept = 0.0  # 整体标定偏移量
        self.temp_coef = 0.0001  # 温度系数
        self.slag_coef = 0.0  # 渣系系数
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'PhosphorusBaselineModel':
        """
        从训练数据中学习脱磷效率
        
        改进：
        1. 统一P_input定义（使用磷浓度%，而非总磷量）
        2. 修正脱磷率估算公式的量纲
        3. 学习整体标定偏移量（intercept）
        4. 考虑温度、渣系等因素
        """
        available_features = self.get_available_features(X)
        
        required = ['铁水P', '石灰']
        if not all(f in available_features for f in required):
            print(f"    警告: P%基线模型缺少必需特征，使用默认参数")
            return self
        
        try:
            # === 1. 计算初始磷含量（浓度，%）===
            # 统一使用浓度，不再混淆总量
            P_initial = X['铁水P'].copy()
            
            # === 2. 计算石灰/磷比例 ===
            # 使用石灰与初始磷负荷的比例
            if '磷负荷' in available_features:
                lime_P_ratio = X['石灰'] / (X['磷负荷'] + 1e-6)
            else:
                # 如果没有磷负荷，使用石灰与金属料总量的比例作为替代
                if '金属料总量' in available_features:
                    lime_P_ratio = X['石灰'] / (X['金属料总量'] + 1e-6)
                else:
                    lime_P_ratio = X['石灰'] / 100  # 粗略估计
            
            # === 3. 估计脱磷率（量纲一致）===
            # 脱磷率 = (初始磷浓度 - 终点磷浓度) / 初始磷浓度
            P_removal_ratio = (P_initial - y) / (P_initial + 1e-8)
            
            # === 4. 使用有效数据估计参数 ===
            mask = (
                (lime_P_ratio > 0) & 
                (P_initial > 0.01) &  # 初始磷含量要有意义
                (np.isfinite(P_removal_ratio)) & 
                (P_removal_ratio >= -0.2) &  # 允许少量负值（测量误差）
                (P_removal_ratio <= 1.0)
            )
            
            if mask.sum() > 10:
                # 简化线性模型：脱磷率 = base_efficiency + lime_factor × 石灰磷负荷比
                valid_ratios = P_removal_ratio[mask]
                valid_lime = lime_P_ratio[mask]
                
                # 基础脱磷效率（截距）
                self.base_dephos_efficiency = np.median(valid_ratios)
                
                # 石灰脱磷系数（斜率）
                # 使用简单线性关系估计
                if valid_lime.std() > 1e-6:
                    # 中位数回归（更鲁棒）
                    lime_effect = valid_ratios - self.base_dephos_efficiency
                    self.lime_factor = np.median(lime_effect / valid_lime)
                else:
                    self.lime_factor = 0.001
                
                print(f"    ✓ 基础脱磷效率: {self.base_dephos_efficiency:.4f}")
                print(f"    ✓ 石灰脱磷系数: {self.lime_factor:.6f}")
                
                # 初始化有效特征列表
                self.effective_features = ['铁水P']  # 铁水P必定有效
                
                # 判断石灰是否有效
                if abs(self.lime_factor) > 1e-6:
                    if '石灰' in available_features:
                        self.effective_features.append('石灰')
                    if '磷负荷' in available_features:
                        self.effective_features.append('磷负荷')
                    elif '金属料总量' in available_features:
                        self.effective_features.append('金属料总量')
                
                # === 5. 学习温度系数 ===
                if '铁水温度' in available_features:
                    temp = X['铁水温度'][mask]
                    # 温度修正：低温有利于脱磷
                    temp_normalized = (temp - 1400) / 100  # 归一化
                    # 估计温度对脱磷率的影响
                    residual = valid_ratios - (self.base_dephos_efficiency + self.lime_factor * valid_lime)
                    if temp_normalized.std() > 1e-6:
                        self.temp_coef = -np.median(residual / temp_normalized)  # 负系数：温度越高脱磷越差
                        print(f"    ✓ 温度系数: {self.temp_coef:.6f}")
                        # 判断温度是否有效
                        if abs(self.temp_coef) > 1e-6:
                            self.effective_features.append('铁水温度')
                
                # === 6. 学习渣系系数 ===
                # 考虑造渣料对脱磷的影响
                if '造渣料总量' in available_features and '金属料总量' in available_features:
                    slag_ratio = X['造渣料总量'][mask] / (X['金属料总量'][mask] + 1e-6)
                    residual = valid_ratios - (
                        self.base_dephos_efficiency + 
                        self.lime_factor * valid_lime + 
                        self.temp_coef * ((X['铁水温度'][mask] - 1400) / 100 if '铁水温度' in available_features else 0)
                    )
                    if slag_ratio.std() > 1e-6:
                        self.slag_coef = np.median(residual / slag_ratio)
                        print(f"    ✓ 渣系系数: {self.slag_coef:.6f}")
                        # 判断渣系是否有效
                        if abs(self.slag_coef) > 1e-6:
                            self.effective_features.append('造渣料总量')
                            if '金属料总量' not in self.effective_features:
                                self.effective_features.append('金属料总量')
                
                # === 7. 计算整体标定偏移量（intercept校正）===
                # 使用学到的参数计算baseline，然后计算与真实值的系统性偏差
                baseline_pred = self._calculate_baseline_internal(X[mask], available_features)
                residual_mean = np.mean(y[mask] - baseline_pred)
                self.intercept = residual_mean
                print(f"    ✓ 整体标定偏移量（intercept）: {self.intercept:.4f}")
                print(f"      （用于消除系统性偏差，残差均值校正到接近0）")
                
                # 输出有效特征信息
                print(f"    ✓ 实际有效的baseline特征: {self.effective_features}")
                print(f"      （系数为0的特征将保留在训练特征中）")
                
            else:
                print(f"    警告: 有效样本不足（仅{mask.sum()}个），使用默认脱磷参数")
                # 即使样本不足，铁水P仍然是有效特征
                self.effective_features = ['铁水P']
                
        except Exception as e:
            import traceback
            print(f"    警告: 学习脱磷效率失败: {e}")
            print(traceback.format_exc())
            # 设置默认有效特征
            self.effective_features = ['铁水P']
            
        return self
    
    def _calculate_baseline_internal(self, X: pd.DataFrame, available_features: List[str]) -> np.ndarray:
        """
        内部方法：计算baseline（不包含intercept）
        用于fit阶段计算residual
        """
        # 初始磷浓度（%）
        P_initial = X['铁水P'].copy()
        
        # 计算脱磷率
        dephos_rate = self.base_dephos_efficiency
        
        # 石灰影响
        if '石灰' in available_features:
            if '磷负荷' in available_features:
                lime_P_ratio = X['石灰'] / (X['磷负荷'] + 1e-6)
            elif '金属料总量' in available_features:
                lime_P_ratio = X['石灰'] / (X['金属料总量'] + 1e-6)
            else:
                lime_P_ratio = X['石灰'] / 100
                
            dephos_rate = dephos_rate + self.lime_factor * lime_P_ratio
        
        # 温度修正
        if '铁水温度' in available_features:
            temp_normalized = (X['铁水温度'] - 1400) / 100
            dephos_rate = dephos_rate - self.temp_coef * temp_normalized
        
        # 渣系修正
        if '造渣料总量' in available_features and '金属料总量' in available_features:
            slag_ratio = X['造渣料总量'] / (X['金属料总量'] + 1e-6)
            dephos_rate = dephos_rate + self.slag_coef * slag_ratio
        
        # 限制脱磷率在合理范围
        dephos_rate = np.clip(dephos_rate, 0, 0.98)
        
        # 计算终点磷含量
        P_final = P_initial * (1 - dephos_rate)
        
        return P_final
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测磷含量baseline
        
        改进的经验公式：
        P_final = P_initial × (1 - 脱磷率) + intercept
        
        其中，脱磷率 = base_efficiency + lime_factor × 石灰磷比 
                      - temp_coef × 温度修正 + slag_coef × 渣系修正
        
        改进点：
        1. 统一使用磷浓度%（而非总磷量）
        2. 所有学习到的系数都被使用
        3. 考虑温度、渣系等多因素影响
        4. 添加intercept整体标定
        5. 移除过度严格的clip限制
        """
        available_features = self.get_available_features(X)
        
        # 初始化baseline为合理的默认值
        baseline = np.full(len(X), 0.15)  # 典型终点磷含量（提高默认值）
        
        try:
            if '铁水P' not in available_features:
                print(f"    警告: 缺少'铁水P'特征，使用默认值")
                return baseline
            
            # === 1. 初始磷浓度（%）===
            # 统一使用浓度，保持量纲一致
            P_initial = X['铁水P'].copy()
            
            # === 2. 计算脱磷率 ===
            # 基础脱磷效率（从fit中学习到的）
            dephos_rate = np.full(len(X), self.base_dephos_efficiency)
            
            # 2.1 石灰影响（主要因素）
            if '石灰' in available_features:
                if '磷负荷' in available_features:
                    lime_P_ratio = X['石灰'] / (X['磷负荷'] + 1e-6)
                elif '金属料总量' in available_features:
                    lime_P_ratio = X['石灰'] / (X['金属料总量'] + 1e-6)
                else:
                    lime_P_ratio = X['石灰'] / 100  # 粗略估计
                
                # 使用学习到的lime_factor
                dephos_rate = dephos_rate + self.lime_factor * lime_P_ratio
            
            # 2.2 温度修正（低温有利于脱磷）
            if '铁水温度' in available_features and abs(self.temp_coef) > 1e-8:
                temp_normalized = (X['铁水温度'] - 1400) / 100
                dephos_rate = dephos_rate - self.temp_coef * temp_normalized
            
            # 2.3 渣系修正（造渣料影响）
            if ('造渣料总量' in available_features and 
                '金属料总量' in available_features and 
                abs(self.slag_coef) > 1e-8):
                slag_ratio = X['造渣料总量'] / (X['金属料总量'] + 1e-6)
                dephos_rate = dephos_rate + self.slag_coef * slag_ratio
            
            # 2.4 其他渣系因素
            # 如果有碱度信息，也可以考虑
            if '碱度' in available_features:
                # 碱度越高，脱磷越好（简化处理）
                basicity_factor = (X['碱度'] - 3.0) / 2.0  # 归一化到合理范围
                dephos_rate = dephos_rate + 0.05 * basicity_factor  # 碱度对脱磷的正向影响
            
            # === 3. 限制脱磷率在合理范围 ===
            # 不要过于严格，允许更大范围
            dephos_rate = np.clip(dephos_rate, 0, 0.98)
            
            # === 4. 计算终点磷含量 ===
            baseline = P_initial * (1 - dephos_rate)
            
            # === 5. 添加整体标定偏移量（intercept）===
            # 用于消除系统性偏差
            baseline = baseline + self.intercept
            
            # === 6. 合理的范围限制 ===
            # 放宽上限，避免系统性低估
            # 根据实际数据，终点磷含量可能在0.005到0.3+范围内
            baseline = np.clip(baseline, 0.003, 0.35)
            
        except Exception as e:
            import traceback
            print(f"    警告: P%基线计算失败: {e}，使用默认值")
            print(traceback.format_exc())
            
        return baseline


class TemperatureBaselineModel(BaselineModel):
    """
    熔池温度基线模型
    
    物理原理：
    - 热量平衡：输入热量 - 冷却损失 + 反应放热 = 终点热量
    - 铁水带入显热、氧化反应放热（主要热源）
    - 废钢、铁矿石等冷却物料（主要热损）
    """
    
    def __init__(self, baseline_features: List[str]):
        super().__init__("熔池温度", baseline_features)
        # 热量系数（将在fit中学习）
        self.heat_efficiency = 0.7  # 热量传递效率
        self.cooling_coef = 300  # 冷却物料温降系数（°C/吨）
        self.reaction_heat_coef = 0.8  # 反应放热系数
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'TemperatureBaselineModel':
        """
        从训练数据中学习热平衡系数
        """
        available_features = self.get_available_features(X)
        
        required = ['铁水温度', '铁水重量', '废钢重量', '金属料总量']
        if not all(f in available_features for f in required):
            print(f"    警告: 熔池温度基线模型缺少必需特征，使用默认参数")
            return self
        
        try:
            # 计算热量输入（铁水显热）
            heat_input = X['铁水温度'] * X['铁水重量']
            
            # 计算冷却效应
            cooling_load = X['废钢重量']
            if '铁矿石' in available_features:
                cooling_load = cooling_load + X['铁矿石']
            
            # 计算反应放热
            reaction_heat = np.zeros(len(X))
            if all(f in available_features for f in ['碳负荷', '硅负荷']):
                # 简化：主要考虑C和Si的氧化放热
                reaction_heat = X['碳负荷'] * 8 + X['硅负荷'] * 7
            
            # 估计系数
            # 简化模型：T_final = heat_efficiency * (T_hot * m_hot + reaction_heat) / m_total - cooling_coef * m_scrap / m_total
            
            # 计算理论温度
            heat_total = heat_input + reaction_heat * self.reaction_heat_coef
            mass_weighted_heat = heat_total / (X['金属料总量'] + 1e-6)
            cooling_effect = cooling_load / (X['金属料总量'] + 1e-6)
            
            # 使用中位数估计系数（更鲁棒）
            mask = (mass_weighted_heat > 0) & (cooling_effect >= 0) & (np.isfinite(y))
            
            if mask.sum() > 10:
                # 估计热量效率
                temp_from_heat = mass_weighted_heat[mask]
                temp_loss_from_cooling = cooling_effect[mask] * self.cooling_coef
                predicted_temp = temp_from_heat - temp_loss_from_cooling
                
                if (predicted_temp > 0).all():
                    self.heat_efficiency = np.median(y[mask] / predicted_temp)
                    print(f"    ✓ 学习到的热量效率: {self.heat_efficiency:.4f}")
                    print(f"    ✓ 冷却系数: {self.cooling_coef:.2f} °C/吨")
                    
                    # 设置有效特征
                    self.effective_features = ['铁水温度', '铁水重量', '金属料总量']
                    if abs(self.heat_efficiency) > 1e-6:
                        if '废钢重量' in available_features:
                            self.effective_features.append('废钢重量')
                        if '碳负荷' in available_features:
                            self.effective_features.append('碳负荷')
                        if '硅负荷' in available_features:
                            self.effective_features.append('硅负荷')
                        if '锰负荷' in available_features:
                            self.effective_features.append('锰负荷')
                        if '铁矿石' in available_features:
                            self.effective_features.append('铁矿石')
                    
                    print(f"    ✓ 实际有效的baseline特征: {self.effective_features}")
            else:
                print(f"    警告: 有效样本不足，使用默认热平衡参数")
                # 最基本的特征
                self.effective_features = ['铁水温度', '铁水重量', '金属料总量']
                
        except Exception as e:
            print(f"    警告: 学习热平衡系数失败: {e}")
            # 设置默认有效特征
            self.effective_features = ['铁水温度', '铁水重量', '金属料总量']
            
        return self
        
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测熔池温度baseline
        
        热平衡公式：
        T_final = [T_hot × m_hot + ΔH_reaction - ΔH_cooling] / m_total
        
        其中：
        - T_hot × m_hot: 铁水显热
        - ΔH_reaction: 氧化反应放热（C, Si, Mn等）
        - ΔH_cooling: 冷却物料吸热（废钢、铁矿石等）
        """
        available_features = self.get_available_features(X)
        
        # 初始化baseline
        baseline = np.full(len(X), 1650.0)  # 典型终点温度
        
        try:
            # 1. 铁水显热
            heat_input = np.zeros(len(X))
            if '铁水温度' in available_features and '铁水重量' in available_features:
                heat_input = X['铁水温度'] * X['铁水重量']
            
            # 2. 反应放热
            reaction_heat = np.zeros(len(X))
            if '碳负荷' in available_features:
                reaction_heat += X['碳负荷'] * 8  # C氧化放热
            if '硅负荷' in available_features:
                reaction_heat += X['硅负荷'] * 7  # Si氧化放热
            if '锰负荷' in available_features:
                reaction_heat += X['锰负荷'] * 1.5  # Mn氧化放热
            
            # 3. 冷却负荷
            cooling_load = np.zeros(len(X))
            if '废钢重量' in available_features:
                cooling_load += X['废钢重量']
            if '铁矿石' in available_features:
                cooling_load += X['铁矿石']
            
            # 4. 计算终点温度
            if '金属料总量' in available_features:
                total_mass = X['金属料总量'] + 1e-6
                
                # 热量平衡
                total_heat = heat_input + reaction_heat * self.reaction_heat_coef
                heat_per_mass = total_heat / total_mass
                cooling_per_mass = cooling_load / total_mass
                
                # 终点温度
                baseline = self.heat_efficiency * heat_per_mass - self.cooling_coef * cooling_per_mass
                
                # 限制在合理范围内
                baseline = np.clip(baseline, 1550, 1750)
            else:
                # 简化估计
                if '铁水温度' in available_features:
                    baseline = X['铁水温度'] - 50  # 粗略估计降温50度
                    baseline = np.clip(baseline, 1550, 1750)
                
        except Exception as e:
            print(f"    警告: 熔池温度基线计算失败: {e}，使用默认值")
            
        return baseline


class BaselineModelFactory:
    """基线模型工厂类"""
    
    @staticmethod
    def create_model(target: str, baseline_features: List[str]) -> Optional[BaselineModel]:
        """
        创建指定目标的基线模型
        
        Args:
            target: 目标变量名称
            baseline_features: 用于基线计算的特征列表
            
        Returns:
            基线模型实例，如果目标不支持则返回None
        """
        model_map = {
            'C%': CarbonBaselineModel,
            'P%': PhosphorusBaselineModel,
            '熔池温度': TemperatureBaselineModel
        }
        
        model_class = model_map.get(target)
        
        if model_class is None:
            print(f"警告: 目标 '{target}' 不支持残差学习")
            return None
        
        return model_class(baseline_features)
    
    @staticmethod
    def get_supported_targets() -> List[str]:
        """返回支持残差学习的目标列表"""
        return ['C%', 'P%', '熔池温度']


def calculate_baseline_predictions(X_train: pd.DataFrame, 
                                   X_test: pd.DataFrame,
                                   y_train: pd.Series,
                                   target: str,
                                   baseline_features: List[str],
                                   save_dir: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    计算训练集和测试集的baseline预测值
    
    Args:
        X_train: 训练集特征
        X_test: 测试集特征
        y_train: 训练集标签（用于学习baseline参数）
        target: 目标变量名称
        baseline_features: 用于baseline计算的特征
        save_dir: 保存目录（可选）
        
    Returns:
        (train_baseline, test_baseline, effective_features): 训练集和测试集的baseline预测值，以及实际有效的特征列表
    """
    print(f"\n{'='*80}")
    print(f"计算Baseline预测 - 目标: {target}")
    print("="*80)
    
    # 创建baseline模型
    baseline_model = BaselineModelFactory.create_model(target, baseline_features)
    
    if baseline_model is None:
        print(f"  目标 '{target}' 不支持残差学习，返回零baseline")
        return np.zeros(len(X_train)), np.zeros(len(X_test)), []
    
    print(f"  Baseline特征: {baseline_features}")
    
    # 训练baseline模型
    print(f"  正在从训练数据学习baseline参数...")
    baseline_model.fit(X_train, y_train)
    
    # 预测baseline
    print(f"  正在计算baseline预测值...")
    train_baseline = baseline_model.predict(X_train)
    test_baseline = baseline_model.predict(X_test)
    
    # 统计信息
    print(f"\n  Baseline预测统计:")
    print(f"    训练集 - 均值: {train_baseline.mean():.4f}, 标准差: {train_baseline.std():.4f}")
    print(f"    测试集 - 均值: {test_baseline.mean():.4f}, 标准差: {test_baseline.std():.4f}")
    
    # 计算baseline的MAE
    from sklearn.metrics import mean_absolute_error
    train_mae = mean_absolute_error(y_train, train_baseline)
    print(f"    训练集baseline MAE: {train_mae:.4f}")
    
    # 获取实际有效的特征
    effective_features = baseline_model.get_effective_features()
    
    # 保存baseline预测结果
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存预测值
        baseline_results = pd.DataFrame({
            'train_baseline': train_baseline,
            'train_actual': y_train.values,
            'train_residual': y_train.values - train_baseline
        })
        baseline_train_path = os.path.join(save_dir, 'baseline_train.csv')
        baseline_results.to_csv(baseline_train_path, index=False, encoding='utf-8-sig')
        
        # 保存模型参数
        params_path = os.path.join(save_dir, 'baseline_params.json')
        with open(params_path, 'w', encoding='utf-8') as f:
            json.dump({
                'target': target,
                'baseline_features': baseline_features,
                'baseline_params': baseline_model.baseline_params,
                'train_mae': float(train_mae),
                'train_baseline_mean': float(train_baseline.mean()),
                'train_baseline_std': float(train_baseline.std())
            }, f, indent=4, ensure_ascii=False)
        
        print(f"  ✓ Baseline结果已保存: {save_dir}")
    
    print("="*80)
    
    return train_baseline, test_baseline, effective_features
