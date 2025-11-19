# 用于检测和打印模型信息
import torch
import torch.nn as nn
from pathlib import Path
import numpy as np
import sys
import os
# 确保可以 import src 包中的模块
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.model import ButterflyNet
from src.utils import load_yaml
from torchinfo import summary

def main(config_path='config.yaml', device_str=None):
    cfg = load_yaml(config_path)
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    input_size = cfg['data']['input_size']
    input_size = int(input_size)
    num_classes = cfg['model'].get('num_classes', cfg.get('data',{}).get('num_classes', None))
    model = ButterflyNet(num_classes=num_classes, input_size=input_size, dropout=cfg['model'].get('dropout', 0.5)).to(device)
    print("==== torchinfo summary (detailed) ====")
    # summary 返回对象，可以打印或写文件
    info = summary(model, input_size=(1,3,input_size,input_size), device=str(device))

if __name__ == "__main__":
    import sys
    cfg = sys.argv[1] if len(sys.argv) > 1 else 'config.yaml'
    dev = sys.argv[2] if len(sys.argv) > 2 else None
    main(cfg, dev)
