# 模型文件，卷积神经网络设计
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_ch=3, out_ch=256, kernel_size=3, pool = True, dropout=0.25):
        super(ConvBlock, self).__init__()
        # 卷积层
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size//2)
        # 激活函数，使用ReLU
        self.relu = nn.ReLU(inplace=True)
        # 批量归一化
        self.bn = nn.BatchNorm2d(out_ch) 
        # 池化层，把宽高都缩小为原来的一半
        self.pool = nn.MaxPool2d(2) if pool else None
        # 随机丢弃，防止过拟合
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.bn(x)
        if self.pool:
            x = self.pool(x)
        if self.dropout:
            x = self.dropout(x)
        return x
        
class ButterflyNet(nn.Module):
    def __init__(self, num_classes=50, input_size=180, dropout=0.5):
        super(ButterflyNet, self).__init__()
        self.features = nn.Sequential(
        ConvBlock(3, 64, pool=True, dropout=0.15),
        ConvBlock(64, 128, pool=True, dropout=0.15),
        ConvBlock(128, 256, pool=True, dropout=0.2),
        ConvBlock(256, 512, pool=False, dropout=0.25),
        nn.AdaptiveAvgPool2d((1,1)) # 全局平均池化，目的是将特征图的宽高都变为1
        )
        self.classifier = nn.Sequential(
        nn.Flatten(),   
        nn.Linear(512, 1024),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x
    
    # 获取最后一层的输出，用于可视化
    def get_last_conv(self):
        last = None
        for m in self.features.modules():
            if isinstance(m, nn.Conv2d):
                last = m
        return last