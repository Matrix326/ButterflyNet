# 工具函数文件
import os
import random
import numpy as np
import torch
import yaml
import shutil
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 确保可复现
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 创建目录
def mkdir_if_missing(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

# 将配置文件保存到日志目录方便之后找对应训练的配置
def save_config(cfg_path, dst_dir):
    mkdir_if_missing(dst_dir)
    shutil.copy(cfg_path, os.path.join(dst_dir, os.path.basename(cfg_path)))

# 加载yaml配置文件，返回字典
def load_yaml(path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

# 用于计算分类任务的各种指标
def compute_metrics(y_true, y_pred, target_names=None):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    report = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    return {
        'accuracy': acc, # 准确率
        'precision_macro': precision, # 精确率
        'recall_macro': recall, 
        'f1_macro': f1, 
        'report': report,
        'confusion_matrix': cm
    }

# 类型转换函数
def to_float(x, default):
    try:
        return float(x)
    except Exception:
        return default

def to_int(x, default):
    try:
        return int(x)
    except Exception:
        return default

def to_str(x, default):
    try:
        return str(x)
    except Exception:
        return default
