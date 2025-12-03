"""
主程序入口
"""
from pipeline import SteelmakingPipeline
from config import DATA_FILE, CURRENT_RESULT_DIR, TARGETS_TO_TRAIN, TARGET_COLUMNS


def main():
    """主函数"""
    # 显示训练配置
    print("="*80)
    print("转炉炼钢预测模型训练")
    print("="*80)
    
    if TARGETS_TO_TRAIN is None:
        print(f"\n本次将训练所有目标: {TARGET_COLUMNS}")
    else:
        print(f"\n本次只训练选定目标: {TARGETS_TO_TRAIN}")
    
    print(f"\n提示: 可在 config.py 中修改 TARGETS_TO_TRAIN 来选择要训练的目标")
    print("  - TARGETS_TO_TRAIN = None  # 训练所有目标")
    print("  - TARGETS_TO_TRAIN = ['C%']  # 只训练C%")
    print("  - TARGETS_TO_TRAIN = ['C%', 'P%']  # 训练C%和P%")
    
    # 创建Pipeline实例
    pipeline = SteelmakingPipeline(DATA_FILE)
    
    # 运行Pipeline
    success = pipeline.run()
    
    if success:
        print("\n" + "="*80)
        print("✓ 训练Pipeline执行成功！")
        print("="*80)
        print(f"\n结果文件夹: {CURRENT_RESULT_DIR}")
        print("\n主文件夹生成的文件:")
        print("  - 评估报告: evaluation_report.txt")
        print("  - 评估指标: evaluation_metrics.csv")
        print("  - 容差准确率统计: tolerance_accuracy.csv")
        print("  - 最优参数: best_params_summary.json")
        print("  - 最优模型预测图: best_model_predictions.png")
        print("  - 特征重要性图: feature_importance.png")
        print("  - 特征重要性汇总: feature_importance_all.csv")
        print("  - 模型对比图: model_mae_comparison.png")
        print("\n各目标变量子文件夹中:")
        print("  - 最优模型文件: *_model.pkl")
        print("  - 最优参数: *_params.json")
        print("  - 特征列表: feature_list.txt")
        print("  - 特征重要性: feature_importance.csv")
    else:
        print("\n" + "="*80)
        print("❌ 训练Pipeline执行失败！")
        print("="*80)


if __name__ == "__main__":
    main()

