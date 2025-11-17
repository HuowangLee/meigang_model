"""
转炉冶炼预测模型训练脚本
实现多目标回归模型，预测终点C%、温度、P%和定O
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
import warnings
warnings.filterwarnings('ignore')

# 尝试导入XGBoost和LightGBM
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("警告: 未安装xgboost，将跳过XGBoost模型")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    print("警告: 未安装lightgbm，将跳过LightGBM模型")

from sklearn.ensemble import RandomForestRegressor
from datetime import datetime
import pickle
import os

class ConverterSteelModel:
    """转炉冶炼预测模型"""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.label_encoders = {}
        self.feature_names = []
        self.target_names = ['C%', '熔池温度', 'P%', '定O']
        
    def load_data(self, csv_file):
        """加载数据"""
        print("\n" + "="*60)
        print("【步骤1】加载数据")
        print("="*60)
        
        print(f"\n正在读取: {csv_file}")
        df = pd.read_csv(csv_file)
        print(f"[OK] 数据加载完成: {len(df)} 条记录, {len(df.columns)} 个字段")
        
        return df
    
    def prepare_features(self, df):
        """准备特征和目标变量"""
        print("\n" + "="*60)
        print("【步骤2】特征准备")
        print("="*60)
        
        # 定义特征和目标
        id_cols = ['炉次号']
        time_cols = ['传输时间']
        target_cols = ['C%', '熔池温度', 'P%', '定O']
        
        # 分类特征需要编码
        categorical_cols = ['班组', '钢种', '班次时段']
        
        # 排除不用于训练的列
        exclude_cols = id_cols + time_cols + target_cols
        
        # 获取特征列
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        print(f"\n特征分类:")
        print(f"  ID列: {len(id_cols)}")
        print(f"  时间列: {len(time_cols)}")
        print(f"  分类特征: {len([c for c in categorical_cols if c in feature_cols])}")
        print(f"  数值特征: {len([c for c in feature_cols if c not in categorical_cols])}")
        print(f"  目标变量: {len(target_cols)}")
        print(f"  总特征数: {len(feature_cols)}")
        
        # 处理分类特征
        df_processed = df.copy()
        print(f"\n正在编码分类特征...")
        for col in categorical_cols:
            if col in df_processed.columns:
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                self.label_encoders[col] = le
                print(f"  {col}: {len(le.classes_)} 个类别")
        
        # 提取特征和目标
        X = df_processed[feature_cols].values
        y = df_processed[target_cols].values
        
        self.feature_names = feature_cols
        
        print(f"\n[OK] 特征准备完成")
        print(f"  特征矩阵形状: {X.shape}")
        print(f"  目标矩阵形状: {y.shape}")
        
        return X, y, df_processed
    
    def split_data(self, X, y, test_size=0.15, val_size=0.15, random_state=42):
        """划分训练集、验证集和测试集"""
        print("\n" + "="*60)
        print("【步骤3】数据划分")
        print("="*60)
        
        # 先划分出测试集
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # 再从剩余数据中划分验证集
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state
        )
        
        print(f"\n数据集划分:")
        print(f"  训练集: {len(X_train)} 条 ({len(X_train)/len(X)*100:.1f}%)")
        print(f"  验证集: {len(X_val)} 条 ({len(X_val)/len(X)*100:.1f}%)")
        print(f"  测试集: {len(X_test)} 条 ({len(X_test)/len(X)*100:.1f}%)")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def scale_features(self, X_train, X_val, X_test):
        """标准化特征"""
        print("\n" + "="*60)
        print("【步骤4】特征标准化")
        print("="*60)
        
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        print(f"\n[OK] 特征标准化完成")
        print(f"  均值: {self.scaler.mean_[:5]} ...")
        print(f"  标准差: {self.scaler.scale_[:5]} ...")
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def train_model(self, X_train, y_train, X_val, y_val, model_type='random_forest'):
        """训练模型"""
        print("\n" + "="*60)
        print(f"【步骤5】模型训练 - {model_type}")
        print("="*60)
        
        if model_type == 'xgboost' and HAS_XGB:
            print("\n使用XGBoost模型...")
            base_model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'lightgbm' and HAS_LGB:
            print("\n使用LightGBM模型...")
            base_model = lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
        else:
            print("\n使用随机森林模型...")
            base_model = RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                random_state=42,
                n_jobs=-1,
                verbose=0
            )
        
        # 使用MultiOutputRegressor包装
        self.model = MultiOutputRegressor(base_model)
        
        print("开始训练...")
        self.model.fit(X_train, y_train)
        print("[OK] 训练完成!")
        
        # 验证集评估
        print("\n验证集预测中...")
        y_val_pred = self.model.predict(X_val)
        
        print("\n验证集性能:")
        self._print_metrics(y_val, y_val_pred)
        
        return self.model
    
    def evaluate(self, X_test, y_test):
        """评估模型"""
        print("\n" + "="*60)
        print("【步骤6】模型评估")
        print("="*60)
        
        print("\n测试集预测中...")
        y_pred = self.model.predict(X_test)
        
        print("\n测试集性能:")
        self._print_metrics(y_test, y_pred)
        
        return y_pred
    
    def _print_metrics(self, y_true, y_pred):
        """打印评估指标"""
        print("\n" + "-"*80)
        print(f"{'目标变量':<12} | {'MAE':<10} | {'RMSE':<10} | {'R²':<8} | {'MAPE(%)':<10}")
        print("-"*80)
        
        for i, target in enumerate(self.target_names):
            mae = mean_absolute_error(y_true[:, i], y_pred[:, i])
            rmse = np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i]))
            r2 = r2_score(y_true[:, i], y_pred[:, i])
            
            # 计算MAPE（避免除零）
            mask = y_true[:, i] != 0
            if mask.sum() > 0:
                mape = np.mean(np.abs((y_true[mask, i] - y_pred[mask, i]) / y_true[mask, i])) * 100
            else:
                mape = 0
            
            print(f"{target:<12} | {mae:<10.4f} | {rmse:<10.4f} | {r2:<8.4f} | {mape:<10.2f}")
        
        print("-"*80)
    
    def feature_importance(self, top_n=20):
        """特征重要性分析"""
        print("\n" + "="*60)
        print("【步骤7】特征重要性分析")
        print("="*60)
        
        # 获取每个目标的特征重要性
        importances_list = []
        for i, estimator in enumerate(self.model.estimators_):
            if hasattr(estimator, 'feature_importances_'):
                importances_list.append(estimator.feature_importances_)
        
        if not importances_list:
            print("\n该模型不支持特征重要性分析")
            return
        
        # 计算平均重要性
        avg_importance = np.mean(importances_list, axis=0)
        
        # 排序
        indices = np.argsort(avg_importance)[::-1][:top_n]
        
        print(f"\nTop {top_n} 重要特征:")
        print("-"*60)
        print(f"{'排名':<6} | {'特征名':<30} | {'重要性':<10}")
        print("-"*60)
        
        for rank, idx in enumerate(indices, 1):
            print(f"{rank:<6} | {self.feature_names[idx]:<30} | {avg_importance[idx]:<10.4f}")
        
        print("-"*60)
    
    def save_model(self, model_dir='models'):
        """保存模型"""
        print("\n" + "="*60)
        print("【步骤8】保存模型")
        print("="*60)
        
        # 创建模型目录
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存模型
        model_file = os.path.join(model_dir, f'converter_model_{timestamp}.pkl')
        with open(model_file, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'label_encoders': self.label_encoders,
                'feature_names': self.feature_names,
                'target_names': self.target_names
            }, f)
        
        print(f"\n[OK] 模型已保存到: {model_file}")
        
        return model_file
    
    def load_model(self, model_file):
        """加载模型"""
        print(f"\n正在加载模型: {model_file}")
        with open(model_file, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data['model']
        self.scaler = data['scaler']
        self.label_encoders = data['label_encoders']
        self.feature_names = data['feature_names']
        self.target_names = data['target_names']
        
        print("[OK] 模型加载完成")

def main():
    """主函数"""
    print("\n" + "="*60)
    print("转炉冶炼预测模型训练")
    print("="*60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 数据文件
    csv_file = "转炉冶炼数据_processed.csv"
    
    if not os.path.exists(csv_file):
        print(f"\n[ERROR] 数据文件不存在: {csv_file}")
        print("请先运行 prepare_dataset.py 生成处理后的数据")
        return False
    
    try:
        # 初始化模型
        model = ConverterSteelModel()
        
        # 加载数据
        df = model.load_data(csv_file)
        
        # 准备特征
        X, y, df_processed = model.prepare_features(df)
        
        # 划分数据集
        X_train, X_val, X_test, y_train, y_val, y_test = model.split_data(X, y)
        
        # 特征标准化
        X_train_scaled, X_val_scaled, X_test_scaled = model.scale_features(
            X_train, X_val, X_test
        )
        
        # 训练模型（可选择不同模型）
        # model_type 可选: 'random_forest', 'xgboost', 'lightgbm'
        model_type = 'random_forest'
        if HAS_LGB:
            model_type = 'lightgbm'
        elif HAS_XGB:
            model_type = 'xgboost'
        
        model.train_model(X_train_scaled, y_train, X_val_scaled, y_val, model_type=model_type)
        
        # 测试集评估
        y_pred = model.evaluate(X_test_scaled, y_test)
        
        # 特征重要性
        model.feature_importance(top_n=20)
        
        # 保存模型
        model_file = model.save_model()
        
        print("\n" + "="*60)
        print("训练完成!")
        print("="*60)
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\n模型文件: {model_file}")
        print("\n后续步骤:")
        print("  1. 查看模型性能指标，评估是否满足业务要求")
        print("  2. 分析特征重要性，识别关键控制因素")
        print("  3. 进行误差分析，找出预测不准的样本")
        print("  4. 调整模型参数或尝试其他模型进行优化")
        print("  5. 使用保存的模型进行在线预测")
        
        return True
        
    except Exception as e:
        print(f"\n[ERROR] 错误: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)

