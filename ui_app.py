import torch
import gradio as gr
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import numpy as np
import os
import io

# 导入你的模型
from core.model import CatDogCNN

# ==========================================
# 1. 初始化 (保持一致)
# ==========================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 64
WEIGHTS_PATH = "./resuls/weigth/best_model.pth"

model = CatDogCNN(input_size=IMAGE_SIZE).to(DEVICE)
if os.path.exists(WEIGHTS_PATH):
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
    model.eval()
    print(f"✅ 成功加载权重，准备进行深度演示！")

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==========================================
# 2. 特征图提取逻辑
# ==========================================
def get_feature_maps(img_tensor):
    """
    提取第一层和第二层卷积后的特征，并绘制成一张对比图
    """
    with torch.no_grad():
        # 手动跑前两个 block
        # x 初始: [1, 3, 64, 64]
        # 经过第一层: features[0]是Conv2d, features[1]是ReLU
        feat1 = model.features[0:2](img_tensor) # [1, 16, 64, 64]
        # 经过第二层
        feat2 = model.features[0:5](img_tensor) # [1, 32, 32, 32]
    
    # 将 Tensor 转为图片
    def tensor_to_grid(tensor, num_ch=8):
        # 取出前 num_ch 个通道
        data = tensor[0, :num_ch].cpu().numpy()
        fig, axes = plt.subplots(1, num_ch, figsize=(15, 2))
        for i in range(num_ch):
            axes[i].imshow(data[i], cmap='viridis')
            axes[i].axis('off')
        plt.tight_layout()
        
        # 将 plt 转为 Image 对象返回
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        plt.close()
        buf.seek(0)
        return Image.open(buf)

    grid1 = tensor_to_grid(feat1, num_ch=8) # 展示第一层前8个特征图
    grid2 = tensor_to_grid(feat2, num_ch=8) # 展示第二层前8个特征图
    return grid1, grid2

# ==========================================
# 3. 预测逻辑
# ==========================================
def process_all(input_img):
    if input_img is None: return None, None, None
    
    img = Image.fromarray(input_img).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
    
    # 预测概率
    with torch.no_grad():
        output = model(img_tensor)
        prob = output.item()
    
    label_dict = {"🐱 猫咪": 1-prob, "🐶 狗狗": prob}
    
    # 提取特征图
    f_map1, f_map2 = get_feature_maps(img_tensor)
    
    return label_dict, f_map1, f_map2

# ==========================================
# 4. 构建美化后的 UI
# ==========================================
with gr.Blocks(theme=gr.themes.Soft(), title="CNN 内部原理演示") as demo:
    gr.Markdown("# 🐈 卷积神经网络 (CNN) 内部可视化演示 🐕")
    gr.Markdown("本项目用于 1.5 小时深度学习汇报演示。展示了模型如何通过卷积提取图像特征。")
    
    with gr.Row():
        with gr.Column(scale=1):
            img_in = gr.Image(label="输入图片 (支持拖拽/粘贴)")
            btn = gr.Button("🔍 深度解析图片", variant="primary")
            res_label = gr.Label(label="识别结果")
            
        with gr.Column(scale=2):
            gr.Markdown("### 🧠 神经网络在看什么？")
            map1 = gr.Image(label="第一层卷积输出 (主要识别边缘和纹理)")
            map2 = gr.Image(label="第二层卷积输出 (识别更抽象的局部形状)")
            
    btn.click(fn=process_all, inputs=img_in, outputs=[res_label, map1, map2])
    
    gr.HTML("""
    <div style='background-color: #f0f4f8; padding: 10px; border-radius: 5px;'>
        <b>💡 演示技巧：</b><br>
        1. 传入一张猫脸，观察特征图里是否出现了猫耳朵的轮廓。<br>
        2. 传入一张白背景图，观察第一层卷积是如何精准勾勒出物体边缘的。
    </div>
    """)

if __name__ == "__main__":
    demo.launch()