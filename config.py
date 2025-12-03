"""
配置文件加载器 - 从 YAML 文件读取配置
"""
import os
import yaml
from datetime import datetime

# 加载配置文件
config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    _config = yaml.safe_load(f)

# 路径配置
DATA_DIR = _config['paths']['data_dir']
MODEL_DIR = _config['paths']['model_dir']
RESULT_DIR = _config['paths']['result_dir']
DATA_FILE = os.path.join(DATA_DIR, _config['paths']['data_file'])

# 创建带时间戳的结果目录
TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M%S')
CURRENT_RESULT_DIR = os.path.join(RESULT_DIR, f'run_{TIMESTAMP}')

# 创建必要目录
for dir_path in [MODEL_DIR, RESULT_DIR, CURRENT_RESULT_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 目标变量
TARGET_COLUMNS = _config['target_columns']

# 本次运行要训练的目标
TARGETS_TO_TRAIN = _config['targets_to_train']

# 分类特征
CATEGORICAL_FEATURES = _config['categorical_features']

# 需要排除的特征（添加目标变量到排除列表）
EXCLUDE_FEATURES = _config['exclude_features'] + TARGET_COLUMNS

# 特征工程配置
FEATURE_ENGINEERING_CONFIG = _config['feature_engineering']
USE_METALLURGICAL_FEATURES = FEATURE_ENGINEERING_CONFIG['use_metallurgical_features']
TARGET_SPECIFIC_EXCLUSIONS = FEATURE_ENGINEERING_CONFIG['target_specific_exclusions']

# 残差学习配置
RESIDUAL_LEARNING_CONFIG = _config.get('residual_learning', {'enabled': False})
RESIDUAL_LEARNING_ENABLED = RESIDUAL_LEARNING_CONFIG.get('enabled', False)
RESIDUAL_LEARNING_TARGETS = RESIDUAL_LEARNING_CONFIG.get('targets', {})

# 模型参数
RANDOM_STATE = _config['model']['random_state']
TEST_SIZE = _config['model']['test_size']
N_SPLITS = _config['model']['n_splits']

# SMOTE配置
SMOTE_ENABLED = _config['smote']['enabled']
SMOTE_SAMPLING_STRATEGY = _config['smote']['sampling_strategy']
SMOTE_K_NEIGHBORS = _config['smote']['k_neighbors']
SMOTE_RANDOM_STATE = _config['smote']['random_state']

# 极端值加权配置
EXTREME_VALUE_WEIGHTING_ENABLED = _config['extreme_value_weighting']['enabled']
EXTREME_VALUE_METHOD = _config['extreme_value_weighting']['method']
EXTREME_VALUE_PERCENTILE_LOWER = _config['extreme_value_weighting']['percentile']['lower']
EXTREME_VALUE_PERCENTILE_UPPER = _config['extreme_value_weighting']['percentile']['upper']
EXTREME_VALUE_STD_N = _config['extreme_value_weighting']['std']['n_std']
EXTREME_VALUE_WEIGHT = _config['extreme_value_weighting']['weights']['extreme']
NORMAL_VALUE_WEIGHT = _config['extreme_value_weighting']['weights']['normal']

# 超参数搜索配置
USE_GRID_SEARCH = _config['hyperparameter_search']['use_grid_search']
N_ITER = _config['hyperparameter_search']['n_iter']
CV_SPLITS = _config['hyperparameter_search']['cv_splits']
SCORING = _config['hyperparameter_search']['scoring']

# XGBoost超参数搜索空间
XGBOOST_PARAM_GRID = _config['xgboost_param_grid']

# LightGBM超参数搜索空间
LIGHTGBM_PARAM_GRID = _config['lightgbm_param_grid']

# CatBoost超参数搜索空间
CATBOOST_PARAM_GRID = _config['catboost_param_grid']

# 默认固定参数
XGBOOST_FIXED_PARAMS = {
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    **_config['xgboost_fixed_params']
}

LIGHTGBM_FIXED_PARAMS = {
    'random_state': RANDOM_STATE,
    'n_jobs': -1,
    **_config['lightgbm_fixed_params']
}

CATBOOST_FIXED_PARAMS = {
    'random_state': RANDOM_STATE,
    'thread_count': -1,
    **_config['catboost_fixed_params']
}
