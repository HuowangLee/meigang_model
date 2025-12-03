"""
模型评估和可视化模块
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import os
import json
from config import TARGET_COLUMNS


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, result_dir: str):
        self.result_dir = result_dir
        self.results = {}
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        # 定义不同目标变量的容差范围
        self.tolerance_ranges = {
            '熔池温度': 12.0,      # ±12°C
            'C%': 0.02,            # ±0.02%
            'P%': 0.005,           # ±0.005%
            '定O': 0.02            # 默认使用±0.02%
        }
    
    def calculate_tolerance_accuracy(self, y_true: pd.Series, y_pred: np.ndarray, 
                                    target: str) -> Dict:
        """计算预测结果在容差范围内的准确率
        
        Args:
            y_true: 真实值
            y_pred: 预测值
            target: 目标变量名称
            
        Returns:
            包含统计结果的字典
        """
        tolerance = self.tolerance_ranges.get(target, 0.02)  # 默认±0.02
        
        # 计算误差
        errors = np.abs(y_pred - y_true.values)
        
        # 计算在容差范围内的样本数
        within_tolerance = errors <= tolerance
        n_within = np.sum(within_tolerance)
        n_total = len(y_true)
        
        # 计算百分比
        percentage = (n_within / n_total) * 100
        
        return {
            'tolerance': tolerance,
            'n_within': n_within,
            'n_total': n_total,
            'percentage': percentage,
            'mean_error': np.mean(errors),
            'median_error': np.median(errors),
            'max_error': np.max(errors)
        }
        
    def generate_report(self, best_models: Dict, selectors: Dict, y_test: pd.DataFrame = None):
        """生成评估报告"""
        report_path = os.path.join(self.result_dir, 'evaluation_report.txt')
        
        trained_targets = list(best_models.keys())
        
        # 存储容差统计结果
        tolerance_stats = {}
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("转炉炼钢预测模型评估报告（超参数搜索）\n")
            f.write("="*80 + "\n")
            f.write(f"\n训练的目标变量: {trained_targets}\n")
            
            # 统计启用残差学习的目标
            residual_targets = [t for t in trained_targets if best_models[t].get('use_residual', False)]
            if residual_targets:
                f.write(f"启用残差学习的目标: {residual_targets}\n")
            f.write("\n")
            
            for target in trained_targets:
                if target not in best_models:
                    continue
                
                f.write(f"\n{'='*80}\n")
                f.write(f"目标变量: {target}\n")
                f.write("="*80 + "\n\n")
                
                best_info = best_models[target]
                selector = selectors[target]
                
                # 写入所有模型的对比结果
                f.write("所有模型对比:\n")
                f.write("-" * 80 + "\n")
                for model_name, metrics in best_info['comparison'].items():
                    f.write(f"\n{model_name}:\n")
                    for metric_name, value in metrics.items():
                        f.write(f"  {metric_name}: {value:.6f}\n")
                    
                    # 写入最优超参数
                    trainer = selector.trainers[model_name]
                    if trainer.best_params:
                        f.write(f"  最优参数: {trainer.best_params}\n")
                
                # 写入最优模型
                f.write(f"\n{'='*40}\n")
                f.write(f"最优模型: {best_info['model_name']}\n")
                f.write(f"测试集MAE: {best_info['comparison'][best_info['model_name']]['MAE']:.6f}\n")
                f.write("="*40 + "\n\n")
                
                # 计算并写入容差范围内的统计信息
                if y_test is not None and target in y_test.columns:
                    best_trainer = best_info['trainer']
                    y_true = y_test[target]
                    y_pred = best_trainer.predictions
                    
                    tol_stats = self.calculate_tolerance_accuracy(y_true, y_pred, target)
                    tolerance_stats[target] = tol_stats
                    
                    # 获取容差单位
                    if target == '熔池温度':
                        tol_unit = '°C'
                    else:
                        tol_unit = '%'
                    
                    f.write("容差范围内预测准确率:\n")
                    f.write("-" * 80 + "\n")
                    f.write(f"  容差范围: ±{tol_stats['tolerance']}{tol_unit}\n")
                    f.write(f"  范围内样本数: {tol_stats['n_within']} / {tol_stats['n_total']}\n")
                    f.write(f"  准确率: {tol_stats['percentage']:.2f}%\n")
                    f.write(f"  平均误差: {tol_stats['mean_error']:.6f}\n")
                    f.write(f"  中位误差: {tol_stats['median_error']:.6f}\n")
                    f.write(f"  最大误差: {tol_stats['max_error']:.6f}\n")
                    f.write("\n")
        
        print(f"\n评估报告已保存: {report_path}")
        
        # 生成CSV格式的结果
        self._generate_csv_report(best_models, selectors, tolerance_stats)
        
        # 生成单独的容差统计CSV
        if tolerance_stats:
            self._save_tolerance_stats(tolerance_stats)
        
        # 生成JSON格式的最优参数
        self._save_best_params(best_models, selectors)
    
    def _generate_csv_report(self, best_models: Dict, selectors: Dict, tolerance_stats: Dict = None):
        """生成CSV格式的评估结果"""
        records = []
        
        trained_targets = list(best_models.keys())
        
        for target in trained_targets:
            if target not in best_models:
                continue
            
            best_info = best_models[target]
            
            # 所有模型
            for model_name, metrics in best_info['comparison'].items():
                record = {
                    '目标变量': target, 
                    '模型': model_name,
                    '是否最优': '✓' if model_name == best_info['model_name'] else ''
                }
                record.update(metrics)
                
                # 添加容差统计信息（仅对最优模型）
                if tolerance_stats and target in tolerance_stats and model_name == best_info['model_name']:
                    tol_stats = tolerance_stats[target]
                    record['容差范围'] = f"±{tol_stats['tolerance']}"
                    record['容差内准确率(%)'] = round(tol_stats['percentage'], 2)
                    record['平均误差'] = round(tol_stats['mean_error'], 6)
                    record['中位误差'] = round(tol_stats['median_error'], 6)
                    record['最大误差'] = round(tol_stats['max_error'], 6)
                
                records.append(record)
        
        df = pd.DataFrame(records)
        csv_path = os.path.join(self.result_dir, 'evaluation_metrics.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"评估指标CSV已保存: {csv_path}")
    
    def _save_tolerance_stats(self, tolerance_stats: Dict):
        """保存容差统计结果到CSV"""
        records = []
        
        for target, stats in tolerance_stats.items():
            # 获取容差单位
            if target == '熔池温度':
                tol_unit = '°C'
            else:
                tol_unit = '%'
            
            record = {
                '目标变量': target,
                '容差范围': f"±{stats['tolerance']}{tol_unit}",
                '总样本数': stats['n_total'],
                '范围内样本数': stats['n_within'],
                '容差内准确率(%)': round(stats['percentage'], 2),
                '平均误差': round(stats['mean_error'], 6),
                '中位误差': round(stats['median_error'], 6),
                '最大误差': round(stats['max_error'], 6)
            }
            records.append(record)
        
        df = pd.DataFrame(records)
        csv_path = os.path.join(self.result_dir, 'tolerance_accuracy.csv')
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"容差准确率统计已保存: {csv_path}")
    
    def _save_best_params(self, best_models: Dict, selectors: Dict):
        """保存最优参数"""
        best_params_summary = {}
        
        trained_targets = list(best_models.keys())
        
        for target in trained_targets:
            if target not in best_models:
                continue
            
            selector = selectors[target]
            best_params_summary[target] = {}
            
            for model_name, trainer in selector.trainers.items():
                if trainer.best_params:
                    best_params_summary[target][model_name] = trainer.best_params
        
        params_path = os.path.join(self.result_dir, 'best_params_summary.json')
        with open(params_path, 'w', encoding='utf-8') as f:
            json.dump(best_params_summary, f, indent=4, ensure_ascii=False)
        
        print(f"最优参数摘要已保存: {params_path}")
    
    def plot_best_model_predictions_by_target(self, best_models: Dict, 
                                             processed_data: Dict,
                                             y_test: pd.DataFrame):
        """绘制最优模型的预测结果对比图（使用每个目标的处理后数据）"""
        trained_targets = list(best_models.keys())
        n_targets = len(trained_targets)
        
        # 动态确定子图布局
        if n_targets == 1:
            fig, axes = plt.subplots(1, 1, figsize=(8, 6))
            axes = [axes]
        elif n_targets == 2:
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        elif n_targets == 3:
            fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        else:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        axes = np.atleast_1d(axes).flatten()
        
        colors = {'XGBoost': '#1f77b4', 'LightGBM': '#2ca02c', 'CatBoost': '#d62728'}
        
        for idx, target in enumerate(trained_targets):
            if target not in best_models:
                continue
            
            ax = axes[idx]
            best_info = best_models[target]
            best_trainer = best_info['trainer']
            y_true = y_test[target]
            
            # 使用已保存的预测值（对于残差学习，这应该是加回baseline后的最终预测值）
            if best_trainer.predictions is None:
                raise ValueError(f"{target} 的预测值未缓存，无法绘图！")
            y_pred = best_trainer.predictions
                
            # 验证预测值是否合理（对于残差学习，预测值应该接近实际值）
            if best_info.get('use_residual', False):
                pred_mean = y_pred.mean()
                true_mean = y_true.mean()
                pred_std = y_pred.std()
                true_std = y_true.std()
                print(f"  {target} (残差学习模式 - 绘图验证):")
                print(f"    实际值 - 均值: {true_mean:.4f}, 标准差: {true_std:.4f}")
                print(f"    预测值 - 均值: {pred_mean:.4f}, 标准差: {pred_std:.4f}")
                mean_diff_ratio = abs(pred_mean - true_mean) / (abs(true_mean) + 1e-8)
                if mean_diff_ratio > 0.5:
                    print(f"    ⚠️  警告: 预测值均值与实际值均值差异较大 ({mean_diff_ratio*100:.1f}%)，可能baseline未正确加回！")
                else:
                    print(f"    ✓ 预测值分布合理 (均值差异: {mean_diff_ratio*100:.1f}%)")
            
            # 绘制散点图
            model_name = best_info['model_name']
            ax.scatter(y_true, y_pred, alpha=0.5, s=30,
                     c=colors.get(model_name, 'blue'),
                     label=f"{model_name}")
            
            # 绘制理想预测线
            min_val = y_true.min()
            max_val = y_true.max()
            ax.plot([min_val, max_val], [min_val, max_val], 
                   'k--', lw=2, label='理想预测')
            
            # 绘制容差范围带
            tolerance = self.tolerance_ranges.get(target, 0.02)
            ax.fill_between([min_val, max_val], 
                          [min_val - tolerance, max_val - tolerance],
                          [min_val + tolerance, max_val + tolerance],
                          alpha=0.2, color='green', 
                          label=f'容差范围 (±{tolerance})')
            
            # 添加评估指标和特征数量
            mae = best_info['comparison'][model_name]['MAE']
            r2 = best_info['comparison'][model_name]['R2']
            rmse = best_info['comparison'][model_name]['RMSE']
            
            # 计算容差准确率
            tol_stats = self.calculate_tolerance_accuracy(y_true, y_pred, target)
            
            # 获取特征数量
            n_features = processed_data[target]['X_train'].shape[1]
            
            textstr = (f'MAE: {mae:.4f}\nRMSE: {rmse:.4f}\nR²: {r2:.4f}\n'
                      f'特征数: {n_features}\n'
                      f'容差准确率: {tol_stats["percentage"]:.2f}%')
            ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
                   fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            
            ax.set_xlabel(f'实际值', fontsize=12)
            ax.set_ylabel(f'预测值', fontsize=12)
            ax.set_title(f'{target} - 最优模型: {model_name}', 
                        fontsize=14, fontweight='bold')
            ax.legend(loc='lower right', fontsize=10)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = os.path.join(self.result_dir, 'best_model_predictions.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"最优模型预测对比图已保存: {plot_path}")
    
    def plot_feature_importance_by_target(self, best_models: Dict, 
                                         processed_data: Dict):
        """绘制最优模型的特征重要性（使用每个目标的特征列表）"""
        trained_targets = list(best_models.keys())
        n_targets = len(trained_targets)
        
        # 动态确定子图布局
        if n_targets == 1:
            fig, axes = plt.subplots(1, 1, figsize=(10, 8))
            axes = [axes]
        elif n_targets == 2:
            fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        elif n_targets == 3:
            fig, axes = plt.subplots(1, 3, figsize=(24, 8))
        else:
            fig, axes = plt.subplots(2, 2, figsize=(20, 16))
        
        axes = np.atleast_1d(axes).flatten()
        
        # 存储所有目标的特征重要性数据
        all_importance_data = []
        
        for idx, target in enumerate(trained_targets):
            if target not in best_models or target not in processed_data:
                continue
            
            ax = axes[idx]
            best_info = best_models[target]
            best_trainer = best_info['trainer']
            
            # 获取该目标的特征列表
            feature_names = processed_data[target]['X_train'].columns.tolist()
            
            if hasattr(best_trainer.model, 'feature_importances_'):
                importance = best_trainer.model.feature_importances_
                
                # 检查长度是否一致，如果不一致则进行调整
                if len(importance) != len(feature_names):
                    print(f"  警告: {target} 的特征重要性数组长度 ({len(importance)}) 与特征名称数量 ({len(feature_names)}) 不匹配")
                    # 尝试从模型中获取实际使用的特征
                    if hasattr(best_trainer.model, 'feature_names_in_'):
                        actual_features = best_trainer.model.feature_names_in_
                        if len(actual_features) == len(importance):
                            feature_names = list(actual_features)
                            print(f"  已使用模型的 feature_names_in_ 属性进行匹配")
                    
                    # 如果长度仍然不匹配，截断或填充
                    if len(importance) != len(feature_names):
                        min_len = min(len(importance), len(feature_names))
                        feature_names = feature_names[:min_len]
                        importance = importance[:min_len]
                        print(f"  已截断到最小长度: {min_len}")
                
                # 保存完整的特征重要性数据
                for feat_name, feat_importance in zip(feature_names, importance):
                    all_importance_data.append({
                        '目标变量': target,
                        '模型': best_info['model_name'],
                        '特征名称': feat_name,
                        '重要性': feat_importance
                    })
                
                # 选择Top 20重要特征用于绘图
                top_n = min(20, len(feature_names))
                indices = np.argsort(importance)[-top_n:]
                
                # 绘制条形图
                y_pos = np.arange(len(indices))
                ax.barh(y_pos, importance[indices], alpha=0.7, color='steelblue')
                ax.set_yticks(y_pos)
                ax.set_yticklabels([feature_names[i] for i in indices], fontsize=9)
                ax.set_xlabel('特征重要性', fontsize=12)
                ax.set_title(f'{target} - Top {top_n} 重要特征\n({best_info["model_name"]}, 总特征数: {len(feature_names)})', 
                            fontsize=14, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='x')
                
                # 为每个目标单独保存特征重要性CSV
                target_dir = os.path.join(self.result_dir, target.replace('%', 'pct'))
                target_importance_df = pd.DataFrame({
                    '特征名称': feature_names,
                    '重要性': importance,
                    '排名': range(1, len(feature_names) + 1)
                }).sort_values('重要性', ascending=False).reset_index(drop=True)
                target_importance_df['排名'] = range(1, len(target_importance_df) + 1)
                
                target_importance_path = os.path.join(target_dir, 'feature_importance.csv')
                target_importance_df.to_csv(target_importance_path, index=False, encoding='utf-8-sig')
                print(f"  {target} 特征重要性已保存: {target_importance_path}")
        
        plt.tight_layout()
        plot_path = os.path.join(self.result_dir, 'feature_importance.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"特征重要性图已保存: {plot_path}")
        
        # 保存所有目标的特征重要性汇总
        if all_importance_data:
            all_importance_df = pd.DataFrame(all_importance_data)
            all_importance_path = os.path.join(self.result_dir, 'feature_importance_all.csv')
            all_importance_df.to_csv(all_importance_path, index=False, encoding='utf-8-sig')
            print(f"特征重要性汇总已保存: {all_importance_path}")
    
    def plot_model_comparison(self, selectors: Dict):
        """绘制不同模型的MAE对比"""
        trained_targets = list(selectors.keys())
        n_targets = len(trained_targets)
        
        # 动态确定子图布局
        if n_targets == 1:
            fig, axes = plt.subplots(1, 1, figsize=(8, 6))
            axes = [axes]
        elif n_targets == 2:
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        elif n_targets == 3:
            fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        else:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        axes = np.atleast_1d(axes).flatten()
        
        model_names = ['XGBoost', 'LightGBM', 'CatBoost']
        colors = {'XGBoost': '#1f77b4', 'LightGBM': '#2ca02c', 'CatBoost': '#d62728'}
        
        for idx, target in enumerate(trained_targets):
            if target not in selectors:
                continue
            
            ax = axes[idx]
            selector = selectors[target]
            
            maes = []
            for model_name in model_names:
                mae = selector.comparison_results[model_name]['MAE']
                maes.append(mae)
            
            bars = ax.bar(model_names, maes, 
                         color=[colors[m] for m in model_names],
                         alpha=0.7, edgecolor='black', linewidth=1.5)
            
            # 标注最优模型
            best_idx = np.argmin(maes)
            bars[best_idx].set_edgecolor('gold')
            bars[best_idx].set_linewidth(3)
            
            # 在柱子上显示数值
            for i, (model_name, mae) in enumerate(zip(model_names, maes)):
                ax.text(i, mae, f'{mae:.4f}', 
                       ha='center', va='bottom', fontsize=10, fontweight='bold')
            
            ax.set_ylabel('MAE', fontsize=12)
            ax.set_title(f'{target} - 模型MAE对比', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            # 添加最优模型标注
            ax.text(0.5, 0.95, f'最优: {model_names[best_idx]}', 
                   transform=ax.transAxes,
                   fontsize=11, ha='center', va='top',
                   bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
        
        plt.tight_layout()
        plot_path = os.path.join(self.result_dir, 'model_mae_comparison.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"模型MAE对比图已保存: {plot_path}")

