# plot_metrics.py
import os
import pandas as pd
import matplotlib.pyplot as plt

# CSV 路径与输出图像路径
csv_path = "./logs/metrics_1763561681.csv"
out_dir = "outputs"
os.makedirs(out_dir, exist_ok=True)
out_png = os.path.join(out_dir, "train_val_curves.png")

# 读取 CSV
df = pd.read_csv(csv_path)

# 确保列存在并按 epoch 排序
df = df.sort_values("epoch").reset_index(drop=True)

# 准备用来绘图的数据
epochs = df["epoch"].values
train_loss = df["train_loss"].astype(float).values
val_loss = df["val_loss"].astype(float).values
train_acc = df["train_acc"].astype(float).values
val_acc = df["val_acc"].astype(float).values

# 计算平滑曲线（移动平均），便于观察趋势
def moving_average(x, window=3):
    if window <= 1:
        return x
    return pd.Series(x).rolling(window, min_periods=1, center=True).mean().values

ma_window = 3
train_loss_s = moving_average(train_loss, ma_window)
val_loss_s = moving_average(val_loss, ma_window)
train_acc_s = moving_average(train_acc, ma_window)
val_acc_s = moving_average(val_acc, ma_window)

# 两个子图（loss / accuracy）
plt.figure(figsize=(10, 8))

# Loss subplot
ax1 = plt.subplot(2, 1, 1)
ax1.plot(epochs, train_loss, marker='.', linewidth=1, label='train loss')
ax1.plot(epochs, val_loss, marker='.', linewidth=1, label='val loss')
# 平滑曲线（虚线）
ax1.plot(epochs, train_loss_s, linestyle='--', linewidth=1, label='train loss (MA)')
ax1.plot(epochs, val_loss_s, linestyle='--', linewidth=1, label='val loss (MA)')
ax1.set_xlabel('epoch')
ax1.set_ylabel('loss')
ax1.set_title('Training / Validation Loss')
ax1.grid(True)
ax1.legend(loc='upper right')

# Accuracy subplot
ax2 = plt.subplot(2, 1, 2)
ax2.plot(epochs, train_acc, marker='.', linewidth=1, label='train acc')
ax2.plot(epochs, val_acc, marker='.', linewidth=1, label='val acc')
# 平滑曲线（虚线）
ax2.plot(epochs, train_acc_s, linestyle='--', linewidth=1, label='train acc (MA)')
ax2.plot(epochs, val_acc_s, linestyle='--', linewidth=1, label='val acc (MA)')
ax2.set_xlabel('epoch')
ax2.set_ylabel('accuracy')
ax2.set_title('Training / Validation Accuracy')
ax2.grid(True)
ax2.legend(loc='lower right')

plt.tight_layout()
plt.savefig(out_png, dpi=200)
print(f"Saved figure to {out_png}")
plt.show()
