import torch
import torch.nn as nn

class CatDogCNN(nn.Module):
    def __init__(self, input_size=64):
        """
        初始化猫狗分类CNN网络。
        
        Args:
            input_size (int): 输入图像的长/宽尺寸。默认为 64x64。
                             后续训练中对数据做 resize 时需要传入此值。
        """
        super(CatDogCNN, self).__init__()
        
        # 1. 卷积-激活-池化层 (两个网络层组合)
        self.features = nn.Sequential(
            # 第一层 CNN Block: [B, 3, 64, 64] -> [B, 16, 64, 64] -> [B, 16, 32, 32]
            # 采用 3x3 卷积，填充(padding)=1，保证输出特征图大小不变。
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            # 2x2 MaxPool，步长为2，将特征图宽高减半。
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # 第二层 CNN Block: [B, 16, 32, 32] -> [B, 32, 32, 32] -> [B, 32, 16, 16]
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # 2. 计算展平后的特征维度
        # 在网络实例化时自动计算，不需要手动在 forward 里写硬编码的 view()
        # 两次 2x2 最大池化后，宽高分别缩小为原来的 1/4 (2^2)
        final_spatial_size = input_size // 4 
        # 最终展平后的神经元数量 = 最后一层卷积通道数(32) * 最终高 * 最终宽
        self.flattened_dim = 32 * final_spatial_size * final_spatial_size
        
        # 3. DNN 部分: 两层隐藏层 + 输出层 (均根据你的要求设定)
        self.classifier = nn.Sequential(
            # 隐藏层 1: 宽度建议为 128，ReLU 激活
            nn.Linear(in_features=self.flattened_dim, out_features=128),
            nn.ReLU(),
            
            # 隐藏层 2: 宽度建议为 64，ReLU 激活
            nn.Linear(in_features=128, out_features=64),
            nn.ReLU(),
            
            # 输出层: 二分类只需 1 个神经元，输出 0-1 之间的概率
            nn.Linear(in_features=64, out_features=1),
            # 用户指定输出层用 sigmoid
            nn.Sigmoid() 
        )

    def forward(self, x):
        """
        前向传播逻辑。
        Args:
            x (tensor): 一个 batch 的图像数据，形状为 [batch_size, 3, height, width]
        Returns:
            tensor: 一个 batch 的预测结果（猫/狗的概率），形状为 [batch_size, 1]
        """
        # 第一步：提取卷积特征
        x = self.features(x)
        
        # 第二步：将特征图展平为一维向量，保留 batch 维度。
        x = x.view(x.size(0), -1) 
        
        # 第三步：通过 DNN 进行分类
        x = self.classifier(x)
        
        return x

