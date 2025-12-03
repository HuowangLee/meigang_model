"""
Excel文件结构分析脚本（简化版）
读取Excel文件并输出其结构和表间关系到Markdown文件
"""
import pandas as pd
from datetime import datetime

def analyze_excel_structure(excel_file, output_md):
    """
    分析Excel文件结构并输出到Markdown文件
    
    参数:
        excel_file: Excel文件路径
        output_md: 输出的Markdown文件路径
    """
    # 读取Excel文件
    print(f"正在读取文件: {excel_file}")
    
    # 获取所有sheet名称
    excel_file_obj = pd.ExcelFile(excel_file)
    sheet_names = excel_file_obj.sheet_names
    
    # 读取所有sheet数据
    sheets_data = {}
    for sheet_name in sheet_names:
        sheets_data[sheet_name] = pd.read_excel(excel_file, sheet_name=sheet_name)
    
    # 准备输出内容
    output_lines = []
    output_lines.append(f"# 转炉冶炼数据结构分析\n\n")
    output_lines.append(f"**文件名**: `{excel_file}`  \n")
    output_lines.append(f"**分析时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  \n")
    output_lines.append(f"**Sheet数量**: {len(sheet_names)}  \n")
    output_lines.append(f"**数据规模**: 共 {len(sheets_data[sheet_names[0]])} 条记录\n\n")
    
    # 数据流程说明
    output_lines.append("## 一、数据流程概述\n\n")
    output_lines.append("```\n")
    output_lines.append("终点目标 (冶炼计划)\n")
    output_lines.append("    ↓\n")
    output_lines.append("铁水废钢 (原材料投入) ──→ 通过【炉次号】关联\n")
    output_lines.append("    ↓\n")
    output_lines.append("终点实绩 (冶炼结果)\n")
    output_lines.append("```\n\n")
    
    # 表间关系
    output_lines.append("## 二、表间关联关系\n\n")
    output_lines.append("### 关联字段\n\n")
    output_lines.append("- **主键**: `炉次号` - 唯一标识每一炉冶炼\n")
    output_lines.append("- **时间字段**: `传输时间` - 记录数据传输时间\n\n")
    
    output_lines.append("### 关联说明\n\n")
    output_lines.append("三个表通过 **炉次号** 进行关联：\n\n")
    output_lines.append("- `终点目标` ← **炉次号** → `铁水废钢`\n")
    output_lines.append("- `终点目标` ← **炉次号** → `终点实绩`\n")
    output_lines.append("- `铁水废钢` ← **炉次号** → `终点实绩`\n\n")
    output_lines.append(f"每个炉次号在各表中均为唯一记录（1:1:1关系）\n\n")
    
    # 详细表结构
    output_lines.append("## 三、各表详细结构\n\n")
    
    for idx, sheet_name in enumerate(sheet_names, 1):
        print(f"正在分析 Sheet {idx}/{len(sheet_names)}: {sheet_name}")
        
        df = sheets_data[sheet_name]
        
        output_lines.append(f"### {idx}. {sheet_name}\n\n")
        
        # 表说明
        if sheet_name == "终点目标":
            output_lines.append("**功能**: 记录每炉次的冶炼目标参数和计划值\n\n")
        elif sheet_name == "铁水废钢":
            output_lines.append("**功能**: 记录原材料（铁水和废钢）的重量及化学成分\n\n")
        elif sheet_name == "终点实绩":
            output_lines.append("**功能**: 记录实际冶炼过程的辅料使用量和终点成分\n\n")
        
        output_lines.append(f"**记录数**: {len(df)} 条  \n")
        output_lines.append(f"**字段数**: {len(df.columns)} 个\n\n")
        
        # 字段列表
        output_lines.append("#### 字段列表\n\n")
        output_lines.append("| 序号 | 字段名 | 数据类型 | 说明 |\n")
        output_lines.append("|:----:|--------|----------|------|\n")
        
        for col_idx, col_name in enumerate(df.columns, 1):
            dtype = str(df[col_name].dtype)
            
            # 简化数据类型显示
            if 'int' in dtype:
                dtype_simple = '整数'
            elif 'float' in dtype:
                dtype_simple = '浮点数'
            elif 'datetime' in dtype:
                dtype_simple = '时间'
            elif 'object' in dtype:
                dtype_simple = '文本'
            else:
                dtype_simple = dtype
            
            # 字段说明
            null_count = df[col_name].isna().sum()
            is_empty = (null_count == len(df))
            unique_count = df[col_name].nunique()
            
            description = ""
            if col_name == "炉次号":
                description = "🔑 主键，关联字段"
            elif col_name == "传输时间":
                description = "🕐 时间戳"
            elif is_empty:
                description = "⚠️ 全空字段"
            elif unique_count == 1:
                description = f"常量值"
            elif unique_count <= 10:
                description = f"分类字段 ({unique_count}类)"
            
            output_lines.append(f"| {col_idx} | {col_name} | {dtype_simple} | {description} |\n")
        
        # 数据样例（仅显示前3行，横向展示）
        output_lines.append(f"\n#### 数据样例（前3条）\n\n")
        output_lines.append("```\n")
        output_lines.append(df.head(3).to_string())
        output_lines.append("\n```\n\n")
    
    # 数据质量提示
    output_lines.append("## 四、数据质量注意事项\n\n")
    
    # 检查空值字段
    empty_fields = []
    for sheet_name, df in sheets_data.items():
        for col in df.columns:
            if df[col].isna().sum() == len(df):
                empty_fields.append(f"- `{sheet_name}` 表的 `{col}` 字段全为空值")
    
    if empty_fields:
        output_lines.append("### 空值字段\n\n")
        output_lines.extend([f + "\n" for f in empty_fields])
        output_lines.append("\n")
    
    # 检查常量字段
    constant_fields = []
    for sheet_name, df in sheets_data.items():
        for col in df.columns:
            if df[col].nunique() == 1 and df[col].count() > 0:
                val = df[col].dropna().iloc[0] if df[col].count() > 0 else "N/A"
                constant_fields.append(f"- `{sheet_name}` 表的 `{col}` 字段为常量: {val}")
    
    if constant_fields:
        output_lines.append("### 常量字段\n\n")
        output_lines.extend([f + "\n" for f in constant_fields])
        output_lines.append("\n")
    
    # 写入Markdown文件
    with open(output_md, 'w', encoding='utf-8') as f:
        f.writelines(output_lines)
    
    print(f"\n分析完成！结果已保存到: {output_md}")

if __name__ == "__main__":
    # 分析转炉冶炼数据.xlsx
    input_file = "转炉冶炼数据.xlsx"
    output_file = "转炉冶炼数据_结构分析.md"
    
    try:
        analyze_excel_structure(input_file, output_file)
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

