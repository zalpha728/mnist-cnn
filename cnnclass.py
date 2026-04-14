import torch.nn as nn
import numpy as np
import torch

class cnn2fc1(nn.Module):
    def __init__(self):
        super().__init__()
        #输入：1 * 28 *28
        #输入通道：1， 输出通道：16， 5*5卷积核，每次卷积移动一次
        self.conv1 = nn.Sequential(nn.Conv2d(
            1, 16, 5, 1, 2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        #输入：16 * 14 *14
        #输入通道：16， 输出通道：32， 5*5卷积核，每次卷积移动一次
        self.conv2 = nn.Sequential(nn.Conv2d(
            16, 32, 5, 1, 2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.dropout = nn.Dropout(0.5)  # 随机丢弃50%的神经元
        #输出10种结果
        self.out = nn.Linear(32 * 7 * 7, 10)
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = torch.flatten(x, start_dim=1)
        x = self.dropout(x)  # 展平后、全连接前加Dropout
        x = self.out(x)
        return x
