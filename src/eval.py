# 用于模型评估
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from .model import ButterflyNet
from .utils import compute_metrics, mkdir_if_missing
import seaborn as sns

def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    return ckpt

def evaluate(cfg, test_loader, classes, input_size):
    device = torch.device("cuda")
    ckpt_path = os.path.join(cfg['paths']['ckpt_dir'], 'best_model.pth')
    ckpt = load_checkpoint(ckpt_path, device)
    model = ButterflyNet(num_classes=len(classes), input_size=input_size, dropout=cfg['model'].get('dropout',0.5))
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()

    out_dir = cfg['paths']['outputs_dir']
    mkdir_if_missing(out_dir)

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    metrics = compute_metrics(all_labels, all_preds, target_names=classes)
    print("Test Results:")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(metrics['report'])

    # 保存报告
    with open(os.path.join(out_dir, 'classification_report.txt'), 'w', encoding='utf-8') as f:
        f.write(metrics['report'])

    # 创建详细的混淆矩阵
    cm = metrics['confusion_matrix']
    
    # 绘制详细的混淆矩阵热力图
    plt.figure(figsize=(15, 12))
    
    # 使用原始混淆矩阵，显示具体数值
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'shrink': 0.8})
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'confusion_matrix.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()

    # 绘制简化的混淆矩阵（只显示主要错误）
    plt.figure(figsize=(12, 10))
    # 创建一个掩码，只显示非对角线上有显著错误的情况
    mask = np.eye(len(classes), dtype=bool)
    cm_masked = np.ma.masked_where(mask, cm)
    
    sns.heatmap(cm_masked, annot=False, cmap='Reds', 
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix - Main Errors', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'confusion_matrix_errors.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n详细评估结果已保存到: {out_dir}")
    print("生成的文件包括:")
    print("- classification_report.txt: 分类报告")
    print("- confusion_matrix.png: 混淆矩阵数值图")
    print("- confusion_matrix_errors.png: 主要错误混淆矩阵图")
    
    return metrics