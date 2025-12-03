"""
转炉冶炼数据预处理脚本
功能：
1. 读取Excel三个Sheet并合并
2. 数据清洗和特征工程
3. 输出为单一CSV文件供模型训练使用
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def load_and_merge_data(excel_file):
    """
    加载Excel文件并合并三个表
    
    参数:
        excel_file: Excel文件路径
    返回:
        merged_df: 合并后的DataFrame
    """
    print("=" * 60)
    print("【步骤1】读取数据文件")
    print("=" * 60)
    
    # 读取三个Sheet
    print(f"正在读取: {excel_file}")
    df_target = pd.read_excel(excel_file, sheet_name='终点目标')
    df_material = pd.read_excel(excel_file, sheet_name='铁水废钢')
    df_result = pd.read_excel(excel_file, sheet_name='终点实绩')
    
    print(f"[OK] 终点目标: {len(df_target)} 条记录, {len(df_target.columns)} 个字段")
    print(f"[OK] 铁水废钢: {len(df_material)} 条记录, {len(df_material.columns)} 个字段")
    print(f"[OK] 终点实绩: {len(df_result)} 条记录, {len(df_result.columns)} 个字段")
    
    # 通过炉次号合并
    print("\n正在合并数据...")
    merged_df = df_target.merge(df_material, on='炉次号', how='inner', suffixes=('_目标', '_材料'))
    merged_df = merged_df.merge(df_result, on='炉次号', how='inner')
    
    print(f"[OK] 合并完成: {len(merged_df)} 条记录, {len(merged_df.columns)} 个字段")
    
    # 按炉次号升序排列
    print("\n正在按炉次号升序排列...")
    merged_df = merged_df.sort_values('炉次号', ascending=True).reset_index(drop=True)
    print(f"[OK] 排序完成")
    
    return merged_df

def clean_data(df):
    """
    数据清洗：删除空值字段、常量字段、异常值处理
    
    参数:
        df: 原始合并数据
    返回:
        df_cleaned: 清洗后的数据
    """
    print("\n" + "=" * 60)
    print("【步骤2】数据清洗")
    print("=" * 60)
    
    df_cleaned = df.copy()
    original_cols = len(df_cleaned.columns)
    
    # 2.1 删除全空字段
    print("\n2.1 删除全空字段:")
    null_cols = df_cleaned.columns[df_cleaned.isnull().all()].tolist()
    if null_cols:
        print(f"  删除字段: {null_cols}")
        df_cleaned = df_cleaned.drop(columns=null_cols)
    else:
        print("  无全空字段")
    
    # 2.2 删除常量字段（无预测价值）
    print("\n2.2 删除常量字段:")
    constant_cols = []
    for col in df_cleaned.columns:
        if df_cleaned[col].nunique() == 1 and df_cleaned[col].count() > 0:
            constant_value = df_cleaned[col].dropna().iloc[0]
            constant_cols.append(col)
            print(f"  {col}: {constant_value}")
    
    if constant_cols:
        df_cleaned = df_cleaned.drop(columns=constant_cols)
        print(f"  共删除 {len(constant_cols)} 个常量字段")
    
    # 2.3 处理重复的传输时间字段
    print("\n2.3 处理重复字段:")
    if '传输时间_材料' in df_cleaned.columns:
        df_cleaned = df_cleaned.drop(columns=['传输时间_材料'])
        print("  删除重复字段: 传输时间_材料")
    if '传输时间_目标' in df_cleaned.columns:
        df_cleaned = df_cleaned.rename(columns={'传输时间_目标': '传输时间'})
        print("  重命名字段: 传输时间_目标 -> 传输时间")
    
    # 2.4 处理铁水C=0的异常数据
    print("\n2.4 处理异常值:")
    zero_c_count = (df_cleaned['铁水C'] == 0).sum()
    if zero_c_count > 0:
        print(f"  警告: 发现 {zero_c_count} 条铁水C=0的异常记录")
        print(f"  处理方式: 用铁水C的中位数填充")
        median_c = df_cleaned[df_cleaned['铁水C'] > 0]['铁水C'].median()
        df_cleaned.loc[df_cleaned['铁水C'] == 0, '铁水C'] = median_c
        print(f"  填充值: {median_c:.4f}")
    
    # 2.5 检查并处理其他缺失值
    missing_summary = df_cleaned.isnull().sum()
    missing_cols = missing_summary[missing_summary > 0]
    if len(missing_cols) > 0:
        print(f"\n  发现以下字段存在缺失值:")
        for col, count in missing_cols.items():
            print(f"    {col}: {count} 条 ({count/len(df_cleaned)*100:.2f}%)")
            # 用中位数填充数值型，用众数填充分类型
            if df_cleaned[col].dtype in ['float64', 'int64']:
                df_cleaned[col].fillna(df_cleaned[col].median(), inplace=True)
            else:
                df_cleaned[col].fillna(df_cleaned[col].mode()[0], inplace=True)
        print(f"  已完成缺失值填充")
    
    print(f"\n[OK] 清洗完成: 从 {original_cols} 个字段减少到 {len(df_cleaned.columns)} 个字段")
    
    return df_cleaned

def feature_engineering(df):
    """
    特征工程：生成衍生特征
    
    参数:
        df: 清洗后的数据
    返回:
        df_featured: 添加特征后的数据
    """
    print("\n" + "=" * 60)
    print("【步骤3】特征工程")
    print("=" * 60)
    
    df_featured = df.copy()
    
    # 3.1 时间特征
    print("\n3.1 生成时间特征:")
    df_featured['小时'] = pd.to_datetime(df_featured['传输时间']).dt.hour
    df_featured['星期'] = pd.to_datetime(df_featured['传输时间']).dt.dayofweek
    
    # 班次时段（0-6:夜班, 6-14:早班, 14-22:中班, 22-24:晚班）
    def get_shift(hour):
        if 6 <= hour < 14:
            return '早班'
        elif 14 <= hour < 22:
            return '中班'
        elif 22 <= hour or hour < 6:
            return '夜班'
        else:
            return '其他'
    
    df_featured['班次时段'] = df_featured['小时'].apply(get_shift)
    print("  [OK] 小时、星期、班次时段")
    
    # 3.2 原材料衍生特征
    print("\n3.2 生成原材料特征:")
    df_featured['金属料总量'] = df_featured['铁水重量'] + df_featured['废钢重量']
    df_featured['废钢比'] = df_featured['废钢重量'] / df_featured['金属料总量']
    df_featured['碳负荷'] = df_featured['铁水C'] * df_featured['铁水重量']
    df_featured['硅负荷'] = df_featured['铁水Si'] * df_featured['铁水重量']
    df_featured['锰负荷'] = df_featured['铁水Mn'] * df_featured['铁水重量']
    df_featured['磷负荷'] = df_featured['铁水P'] * df_featured['铁水重量']
    df_featured['硫负荷'] = df_featured['铁水S'] * df_featured['铁水重量']
    print("  [OK] 金属料总量、废钢比、碳负荷、硅负荷、锰负荷、磷负荷、硫负荷")
    
    # 3.3 辅料衍生特征
    print("\n3.3 生成辅料特征:")
    df_featured['造渣料总量'] = df_featured['石灰'] + df_featured['轻烧白云石'] + df_featured['生白云石']
    df_featured['渣量比'] = df_featured['造渣料总量'] / df_featured['金属料总量']
    df_featured['氧气强度'] = df_featured['氧气量'] / df_featured['铁水重量']
    print("  [OK] 造渣料总量、渣量比、氧气强度")
    
    # 3.4 温度差特征
    print("\n3.4 生成温度特征:")
    # 注意：这里的目标温度在数据中是常量，已被删除，如果存在则可以计算温升
    # df_featured['温升需求'] = df_featured['目标温度'] - df_featured['铁水温度']
    print("  [OK] (目标温度字段已删除，跳过温升需求计算)")
    
    print(f"\n[OK] 特征工程完成: 新增 {len(df_featured.columns) - len(df.columns)} 个衍生特征")
    print(f"  总字段数: {len(df_featured.columns)}")
    
    return df_featured

def organize_columns(df):
    """
    整理列顺序：ID、时间、特征、目标
    
    参数:
        df: 特征工程后的数据
    返回:
        df_organized: 整理后的数据
    """
    print("\n" + "=" * 60)
    print("【步骤4】整理数据结构")
    print("=" * 60)
    
    # 定义列的分组
    id_cols = ['炉次号']
    time_cols = ['传输时间', '小时', '星期', '班次时段', '时间间隔']
    
    # 分类特征
    categorical_cols = ['班组', '钢种', '废钢槽号']
    
    # 原材料特征（输入）
    material_cols = [
        '铁水重量', '铁水温度', '铁水包号',
        '铁水C', '铁水Si', '铁水Mn', '铁水P', '铁水S',
        '废钢重量',
        '金属料总量', '废钢比',
        '碳负荷', '硅负荷', '锰负荷', '磷负荷', '硫负荷'
    ]
    
    # 辅料特征（输入）
    additive_cols = [
        '石灰', '轻烧白云石', '生白云石', '铁矿石', '污泥球',
        '造渣料总量', '渣量比'
    ]
    
    # 工艺参数（输入）
    process_cols = ['氧气量', '平均枪位', '氧气强度']
    
    # 目标变量（输出）
    target_cols = ['C%', '熔池温度', 'P%', '定O']
    
    # 按顺序组织列
    ordered_cols = []
    
    # 添加存在的列
    for col_list in [id_cols, time_cols, categorical_cols, material_cols, 
                     additive_cols, process_cols, target_cols]:
        for col in col_list:
            if col in df.columns and col not in ordered_cols:
                ordered_cols.append(col)
    
    # 添加剩余的列
    for col in df.columns:
        if col not in ordered_cols:
            ordered_cols.append(col)
    
    df_organized = df[ordered_cols]
    
    print("\n列分组情况:")
    print(f"  ID列: {len(id_cols)}")
    print(f"  时间列: {len([c for c in time_cols if c in df.columns])}")
    print(f"  分类特征: {len([c for c in categorical_cols if c in df.columns])}")
    print(f"  原材料特征: {len([c for c in material_cols if c in df.columns])}")
    print(f"  辅料特征: {len([c for c in additive_cols if c in df.columns])}")
    print(f"  工艺参数: {len([c for c in process_cols if c in df.columns])}")
    print(f"  目标变量: {len([c for c in target_cols if c in df.columns])}")
    
    return df_organized

def filter_zero_labels(df):
    """
    过滤标签值为0的样本
    
    参数:
        df: 输入数据
    返回:
        df_filtered: 过滤后的数据
    """
    print("\n" + "=" * 60)
    print("【步骤5】过滤标签值为0的样本")
    print("=" * 60)
    
    df_filtered = df.copy()
    original_count = len(df_filtered)
    
    # 定义目标变量
    target_cols = ['C%', '熔池温度', 'P%', '定O']
    
    # 统计每个目标变量的零值情况
    print("\n标签零值统计:")
    for col in target_cols:
        if col in df_filtered.columns:
            zero_count = (df_filtered[col] == 0).sum()
            print(f"  {col}: {zero_count} 条 ({zero_count/len(df_filtered)*100:.2f}%)")
    
    # 过滤掉任何目标变量为0的样本
    print("\n正在过滤标签值为0的样本...")
    for col in target_cols:
        if col in df_filtered.columns:
            df_filtered = df_filtered[df_filtered[col] != 0]
    
    filtered_count = original_count - len(df_filtered)
    print(f"\n[OK] 过滤完成:")
    print(f"  原始样本数: {original_count}")
    print(f"  过滤后样本数: {len(df_filtered)}")
    print(f"  删除样本数: {filtered_count} ({filtered_count/original_count*100:.2f}%)")
    
    return df_filtered

def generate_data_summary(df, output_file):
    """
    生成数据摘要报告
    
    参数:
        df: 处理后的数据
        output_file: 输出文件名
    """
    print("\n" + "=" * 60)
    print("【步骤6】数据摘要")
    print("=" * 60)
    
    print(f"\n最终数据集信息:")
    print(f"  记录数: {len(df)}")
    print(f"  字段数: {len(df.columns)}")
    print(f"  内存占用: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
    
    print(f"\n目标变量统计:")
    target_cols = ['C%', '熔池温度', 'P%', '定O']
    for col in target_cols:
        if col in df.columns:
            print(f"\n  {col}:")
            print(f"    均值: {df[col].mean():.4f}")
            print(f"    标准差: {df[col].std():.4f}")
            print(f"    最小值: {df[col].min():.4f}")
            print(f"    最大值: {df[col].max():.4f}")
            print(f"    中位数: {df[col].median():.4f}")
    
    # 保存详细统计
    summary_file = output_file.replace('.csv', '_summary.txt')
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("转炉冶炼数据集摘要报告\n")
        f.write("=" * 80 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"记录数: {len(df)}\n")
        f.write(f"字段数: {len(df.columns)}\n\n")
        
        f.write("字段列表:\n")
        f.write("-" * 80 + "\n")
        for i, col in enumerate(df.columns, 1):
            f.write(f"{i:3d}. {col:30s} | {str(df[col].dtype):15s} | "
                   f"缺失: {df[col].isnull().sum():5d} | "
                   f"唯一值: {df[col].nunique():5d}\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("描述性统计:\n")
        f.write("=" * 80 + "\n")
        f.write(df.describe().to_string())
        
    print(f"\n[OK] 详细摘要已保存到: {summary_file}")

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("转炉冶炼数据预处理流程")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # 文件路径
    input_file = "../转炉冶炼数据150炉子.xlsx"
    output_file = "../data/转炉冶炼数据150炉子_processed.csv"
    
    try:
        # 步骤1: 加载和合并数据
        df = load_and_merge_data(input_file)
        
        # 步骤2: 数据清洗
        df_cleaned = clean_data(df)
        
        # 步骤3: 特征工程
        df_featured = feature_engineering(df_cleaned)
        
        # 步骤4: 整理列顺序
        df_final = organize_columns(df_featured)
        
        # 步骤5: 过滤标签值为0的样本
        df_final = filter_zero_labels(df_final)
        
        # 步骤6: 生成数据摘要
        generate_data_summary(df_final, output_file)
        
        # 保存为CSV
        print("\n" + "=" * 60)
        print("【步骤7】保存数据")
        print("=" * 60)
        print(f"\n正在保存到: {output_file}")
        df_final.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"[OK] 保存成功!")
        
        # 显示前5行预览
        print("\n数据预览（前5行）:")
        print("-" * 100)
        print(df_final.head().to_string())
        
        print("\n" + "=" * 60)
        print("处理完成!")
        print("=" * 60)
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\n输出文件:")
        print(f"  1. {output_file}")
        print(f"  2. {output_file.replace('.csv', '_summary.txt')}")
        print("\n可以使用此CSV文件进行模型训练!")
        
    except Exception as e:
        print(f"\n[ERROR] 错误: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = main()
    if not success:
        exit(1)

