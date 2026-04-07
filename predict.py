import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os

# 1. 核心改变：导包变得非常简单，因为脚本就在根目录
from core.model import CatDogCNN

def predict_single_image():
    # ==========================================
    # 1. 超参数与路径设置 (必须与训练时一致)
    # ==========================================
    IMAGE_SIZE = 64              # 图像缩放尺寸 (必须与 model.py 里的 input_size 一致)
    
    # 指向你刚才训练保存的“最佳模型”权重 (严格遵循你的拼写 weigth)
    WEIGHTS_PATH = "./resuls/weigth/best_model.pth"
    
    # 类别映射 (ImageFolder 默认 cats=0, dogs=1)
    class_map = {0: "🐱猫 (Cat)", 1: "🐶狗 (Dog)"}
    
    # 自动检测计算设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 当前使用的计算设备: {device}")

    # ==========================================
    # 2. 初始化模型并加载权重
    # ==========================================
    # 实例化模型
    model = CatDogCNN(input_size=IMAGE_SIZE).to(device)
    
    # 检查权重文件是否存在
    if not os.path.exists(WEIGHTS_PATH):
        print(f"❌ 错误：找不到权重文件 '{WEIGHTS_PATH}'。请先运行 train.py 进行训练。")
        return

    # 加载保存的权重 (使用 map_location=cpu 可以确保即使用 CPU 也能加载 GPU 训练的模型)
    try:
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
        model.eval() # 必须开启评估模式！
        print(f"✅ 成功加载模型权重: {WEIGHTS_PATH}")
    except Exception as e:
        print(f"❌ 加载模型出错: {e}")
        return

    # ==========================================
    # 3. 定义图像预处理 (必须与 dataloader.py 的 test 一致)
    # ==========================================
    predict_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), # 缩放
        transforms.ToTensor(),                       # 转为 Tensor
        # 标准化：必须使用与 dataloader.py 相同的 ImageNet 均值和标准差
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
    ])

    # ==========================================
    # 4. 获取用户输入的图片路径并进行预测
    # ==========================================
    print("-" * 40)
    print("请输入你要预测的猫狗图片路径 (例如：C:\\dog.jpg 或 ./test_dog.jpg)")
    image_path = input("👉 输入路径: ").strip().strip('"') # 去掉可能的双引号

    if not os.path.exists(image_path):
        print(f"❌ 错误：找不到图片文件 '{image_path}'。")
        return

    try:
        # a. 打开并转换图像 (确保为 RGB 彩色图)
        img_pil = Image.open(image_path).convert('RGB')
        
        # b. 应用预处理 transforms
        img_tensor = predict_transform(img_pil)
        
        # c. 添加 Batch 维度: [3, 64, 64] -> [1, 3, 64, 64]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        # d. 前向传播
        with torch.no_grad(): # 预测阶段不需要梯度
            output = model(img_tensor)
            
        # e. 解析结果
        probability = output.item() # 获取 sigmoid 输出的 0-1 之间的概率
        
        # 大于 0.5 视为狗，小于等于 0.5 视为猫
        if probability > 0.5:
            predicted_class = 1
            confidence = probability * 100 # 狗的置信度
        else:
            predicted_class = 0
            confidence = (1 - probability) * 100 # 猫的置信度

        print("-" * 40)
        print(f"📊 预测结果: {class_map[predicted_class]}")
        print(f"⭐ 置信度: {confidence:.2f}%")
        print("-" * 40)

    except Exception as e:
        print(f"❌ 处理图片或预测时出错: {e}")

if __name__ == "__main__":
    predict_single_image()