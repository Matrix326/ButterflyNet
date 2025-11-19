# 模型训练
import os
import time
import csv
import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm
from .model import ButterflyNet
from .utils import mkdir_if_missing, to_float, to_int, to_str
from sklearn.metrics import accuracy_score

def train_loop(cfg, train_loader, val_loader, classes, input_size):
    device = torch.device("cuda")

    # 日志目录
    logs_dir = cfg['paths']['logs_dir']
    mkdir_if_missing(logs_dir)
    
    # 权重目录
    ckpt_dir = cfg['paths']['ckpt_dir']
    mkdir_if_missing(ckpt_dir)

    # 输出目录
    outputs_dir = cfg['paths']['outputs_dir']
    mkdir_if_missing(outputs_dir)

    # CSV格式日志文件写入
    csv_path = os.path.join(logs_dir, f"metrics_{int(time.time())}.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc'])

    # 超参数格式强转
    train_cfg = cfg.get('train', {})  
    # 学习率
    lr = to_float(train_cfg.get('learning_rate', 0.001), 0.001)  
    # 权重衰减
    wd = to_float(train_cfg.get('weight_decay', 0.0001), 0.0001)
    # 学习率衰减步长
    step_size = to_int(train_cfg.get('step_size', 10), 10) 
    # 学习率衰减gamma参数
    gamma = to_float(train_cfg.get('gamma', 0.1), 0.1)
    # 优化器类型    
    opt_type = to_str(train_cfg.get('optimizer', 'adam').lower(), 'adam').lower()
    # 轮数
    epochs = to_int(train_cfg.get('epochs', 30), 30)
    # 早停
    patience = to_int(train_cfg.get('patience', 10), 10)
    # 动量参数，只有是SGD时才用
    momentum = to_float(train_cfg.get('momentum', 0.9), 0.9)
    
    # 初始化模型
    num_classes = len(classes)
    dropout_value = cfg['model'].get('dropout', 0.5)
    dropout_float = to_float(dropout_value, 0.5)
    
    model = ButterflyNet(num_classes=num_classes, input_size=input_size, dropout=dropout_float)
    model = model.to(device)

    # 创建优化器
    if opt_type in ['sgd', 'momentum']:
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    # 学习率调度器
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    # 损失函数CE
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_epoch = -1
    wait = 0

    # 训练循环
    for epoch in range(1, epochs+1):
        model.train()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        loop = tqdm(train_loader, desc=f"Epoch {epoch} train")
        for images, labels in loop:
            # 启用GPU
            images = images.to(device)
            labels = labels.to(device)
            # 梯度清零
            optimizer.zero_grad()
            # 前向传播
            outputs = model(images)
            # 计算损失
            loss = criterion(outputs, labels)
            # 反向传播
            loss.backward()
            # 更新参数
            optimizer.step()
            # 计算平均损失
            running_loss += loss.item() * images.size(0)
            # 取最好的预测索引并保存
            preds = outputs.argmax(dim=1).detach().cpu().numpy().tolist()
            all_preds += preds  
            all_labels += labels.detach().cpu().numpy().tolist()  
            # 进度条显示
            loop.set_postfix(loss=loss.item())
        train_loss = running_loss / len(train_loader.dataset)
        train_acc = accuracy_score(all_labels, all_preds)

        # 验证
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []
        with torch.no_grad(): # 不用算梯度
            for images, labels in val_loader:
                # 启用GPU
                images = images.to(device)
                labels = labels.to(device)
                # 前向传播计算损失
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                preds = outputs.argmax(dim=1).detach().cpu().numpy().tolist()
                val_preds += preds
                val_labels += labels.detach().cpu().numpy().tolist()
        val_loss /= len(val_loader.dataset)
        val_acc = accuracy_score(val_labels, val_preds)

        # 记录 CSV
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{train_loss:.6f}", f"{train_acc:.6f}", f"{val_loss:.6f}", f"{val_acc:.6f}"])

        print(f"[Epoch {epoch}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} | val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            wait = 0
            best_path = os.path.join(ckpt_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_acc': val_acc,
                'classes': classes
            }, best_path)
            print(f"saved best model to {best_path} (val_acc={val_acc:.4f})")
        else:
            wait += 1

        # 早停
        if wait >= patience:
            print(f"[Info] early stop at epoch {epoch}, best epoch {best_epoch} val_acc={best_val_acc:.4f}")
            break

        # 学习率步进
        scheduler.step()

    # 训练结束后返回最佳模型路径
    final_best = os.path.join(ckpt_dir, 'best_model.pth')
    if os.path.exists(final_best):
        return final_best
    else:
        # 若没有保存任何模型，则保存最后一次模型
        fallback = os.path.join(ckpt_dir, 'last_model.pth')
        torch.save({'epoch': epoch, 'model_state': model.state_dict()}, fallback)
        return fallback