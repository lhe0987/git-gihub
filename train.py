import torch
import torch.nn as nn
import torch.optim as optim
import os

# 现在的导包变得非常直观
from core.model import CatDogCNN
from utils.dataloader import get_dataloaders
from utils.visualize import TrainingVisualizer

def train_model():
    # ==========================================
    # 1. 超参数与基本设置
    # ==========================================
    EPOCHS = 10                  # 训练轮数
    BATCH_SIZE = 32              # 批次大小
    LR = 0.001                   # 学习率
    IMAGE_SIZE = 64              # 图像缩放尺寸 (必须与 model.py 里的 input_size 一致)
    
    # 自动检测是否可以使用 GPU 跑训练
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 当前使用的计算设备: {device}")

    # ==========================================
    # 2. 初始化模块
    # ==========================================
    # 加载数据 (返回 train_loader, test_loader, classes)
    train_loader, test_loader, _ = get_dataloaders(batch_size=BATCH_SIZE, input_size=IMAGE_SIZE)
    
    # 实例化模型并移动到设备上
    model = CatDogCNN(input_size=IMAGE_SIZE).to(device)
    
    # 实例化画图工具
    visualizer = TrainingVisualizer(save_dir="./resuls/logs")
    
    # 定义损失函数 (Binary Cross Entropy) 和 优化器 (Adam)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    
    # 确保保存权重的文件夹存在 (严格遵循你的拼写 weigth)
    weights_dir = "./resuls/weigth"
    os.makedirs(weights_dir, exist_ok=True)

    # ==========================================
    # 3. 开始训练循环
    # ==========================================
    print("🔥 开始训练...")
    best_test_acc = 0.0 # 用于记录最佳准确率，方便保存最好的模型权重
    
    for epoch in range(1, EPOCHS + 1):
        # ------ A. 训练阶段 ------
        model.train() # 开启训练模式
        train_loss, train_correct, train_total = 0.0, 0, 0
        
        for images, labels in train_loader:
            images = images.to(device)
            # labels 原本形状是 [batch_size]，需要转为 [batch_size, 1] 且为 float 类型以匹配 Sigmoid 输出
            labels = labels.to(device).float().view(-1, 1)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播与优化
            loss.backward()
            optimizer.step()
            
            # 统计
            train_loss += loss.item() * images.size(0)
            # 输出概率大于 0.5 视为分类 1(狗)，否则为 0(猫)
            preds = (outputs > 0.5).float()
            train_correct += (preds == labels).sum().item()
            train_total += images.size(0)
            
        epoch_train_loss = train_loss / train_total
        epoch_train_acc = (train_correct / train_total) * 100

        # ------ B. 测试/验证阶段 ------
        model.eval() # 开启评估模式 (关闭 Dropout 等，虽然我们这个模型没用)
        test_loss, test_correct, test_total = 0.0, 0, 0
        
        with torch.no_grad(): # 测试阶段不需要计算梯度，节省显存
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device).float().view(-1, 1)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                test_loss += loss.item() * images.size(0)
                preds = (outputs > 0.5).float()
                test_correct += (preds == labels).sum().item()
                test_total += images.size(0)
                
        epoch_test_loss = test_loss / test_total
        epoch_test_acc = (test_correct / test_total) * 100

        # ------ C. 打印日志与保存 ------
        print(f"Epoch [{epoch}/{EPOCHS}] "
              f"Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.2f}% | "
              f"Test Loss: {epoch_test_loss:.4f}, Test Acc: {epoch_test_acc:.2f}%")
        
        # 更新画图工具 (会自动保存图片到 resuls/logs)
        visualizer.update(epoch_train_loss, epoch_test_loss, epoch_train_acc, epoch_test_acc, epoch)
        
        # 保存最佳模型权重
        if epoch_test_acc > best_test_acc:
            best_test_acc = epoch_test_acc
            save_path = os.path.join(weights_dir, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"⭐ 发现更好的模型，已保存权重至 {save_path}")

    print("🎉 训练完成！")

if __name__ == "__main__":
    train_model()