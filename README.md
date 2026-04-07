# 🐱🐶 基于 CNN 的猫狗图像分类系统

基于 PyTorch 构建的卷积神经网络（CNN）猫狗二分类项目，包含模型训练、命令行预测和 Gradio Web 可视化演示界面。本项目为研究生课程《智能优化》课程设计作品。

## ✨ 功能特点

- **自定义 CNN 模型**：2 层卷积 + 2 层全连接网络，结构清晰，适合教学演示
- **完整训练流程**：支持 GPU 加速训练，自动保存最佳模型权重，实时绘制训练曲线
- **命令行预测**：输入任意猫狗图片路径即可获得分类结果和置信度
- **Web 可视化演示**：基于 Gradio 的交互式界面，支持卷积特征图可视化，直观展示 CNN 内部工作原理
- **可打包为 exe**：已配置 PyInstaller spec 文件，可打包为独立可执行程序

## 📁 项目结构

```
CNN-core/
├── core/
│   └── model.py            # CNN 模型定义（CatDogCNN）
├── utils/
│   ├── dataloader.py       # 数据加载与预处理（含数据增强）
│   └── visualize.py        # 训练曲线可视化工具
├── resuls/
│   ├── logs/               # 训练曲线图保存目录
│   └── weigth/             # 模型权重保存目录
├── data/                   # 数据集目录（需自行准备，见下文）
│   ├── train/
│   │   ├── cats/
│   │   └── dogs/
│   └── test/
│       ├── cats/
│       └── dogs/
├── train.py                # 模型训练脚本
├── predict.py              # 命令行单图预测脚本
├── ui_app.py               # Gradio Web 可视化演示应用
├── CatDog_Recognition.spec # PyInstaller 打包配置
├── requirements.txt        # Python 依赖列表
└── README.md               # 本文件
```

## 🔧 环境要求

- Python 3.8+
- CUDA（可选，用于 GPU 加速训练）

## 📦 安装

1. **克隆项目**

```bash
git clone https://github.com/<your-username>/CatDog-CNN-Classifier.git
cd CatDog-CNN-Classifier
```

2. **创建虚拟环境（推荐）**

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate
```

3. **安装依赖**

```bash
pip install -r requirements.txt
```

## 📂 数据集准备

本项目使用经典的 [Kaggle 猫狗数据集](https://www.kaggle.com/c/dogs-vs-cats)。请将数据按以下结构组织到 `data/` 目录下：

```
data/
├── train/
│   ├── cats/       # 训练集猫图片
│   └── dogs/       # 训练集狗图片
└── test/
    ├── cats/       # 测试集猫图片
    └── dogs/       # 测试集狗图片
```

> 💡 `ImageFolder` 会自动按文件夹名分配标签：`cats=0`, `dogs=1`。

## 🚀 使用方法

### 1. 训练模型

```bash
python train.py
```

训练过程中会：
- 自动检测并使用 GPU（如可用）
- 每个 Epoch 打印训练/测试的 Loss 和 Accuracy
- 自动保存最佳模型权重到 `resuls/weigth/best_model.pth`
- 自动生成训练曲线图到 `resuls/logs/training_curve.png`

**默认超参数：**

| 参数 | 值 |
|------|-----|
| Epochs | 10 |
| Batch Size | 32 |
| Learning Rate | 0.001 |
| Image Size | 64×64 |

### 2. 命令行预测

```bash
python predict.py
```

运行后输入图片路径即可获得预测结果，例如：

```
👉 输入路径: C:\test_cat.jpg
📊 预测结果: 🐱猫 (Cat)
⭐ 置信度: 95.32%
```

### 3. Web 可视化演示

```bash
python ui_app.py
```

启动后浏览器会自动打开 Gradio 界面，支持：
- 拖拽/粘贴上传图片
- 实时显示分类结果与置信度
- **可视化卷积特征图**：展示第一层和第二层卷积的输出，直观理解 CNN 如何提取图像特征

## 🧠 模型架构

```
CatDogCNN
├── 特征提取层 (features)
│   ├── Conv2d(3→16, 3×3, padding=1) + ReLU + MaxPool2d(2×2)
│   └── Conv2d(16→32, 3×3, padding=1) + ReLU + MaxPool2d(2×2)
└── 分类器 (classifier)
    ├── Linear(32×16×16 → 128) + ReLU
    ├── Linear(128 → 64) + ReLU
    └── Linear(64 → 1) + Sigmoid
```

- **输入**：`[batch_size, 3, 64, 64]` 的 RGB 图像
- **输出**：`[batch_size, 1]` 的概率值（>0.5 为狗，≤0.5 为猫）
- **损失函数**：Binary Cross Entropy (BCELoss)
- **优化器**：Adam (lr=0.001)

## 📊 训练结果

训练完成后，训练曲线图会保存在 `resuls/logs/training_curve.png`：

<!-- 如果有训练曲线图，可取消注释下面这行 -->
<!-- ![训练曲线](resuls/logs/training_curve.png) -->

## 🛠️ 打包为可执行文件

项目已配置 PyInstaller 打包：

```bash
pip install pyinstaller
pyinstaller CatDog_Recognition.spec
```

打包后的程序位于 `dist/CatDog_Recognition/` 目录。

## 📄 License

本项目仅用于学术课程设计，欢迎学习参考。

## 🙏 致谢

- [PyTorch](https://pytorch.org/)
- [Gradio](https://gradio.app/)
- [Kaggle Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats)
