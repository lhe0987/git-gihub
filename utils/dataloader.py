import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def get_dataloaders(data_dir='./data', batch_size=32, input_size=64):
    """
    构建并返回训练集和测试集的数据加载器 (DataLoader)。
    
    Args:
        data_dir (str): 数据集根目录路径，默认为 './data'。
        batch_size (int): 批次大小，默认为 32。
        input_size (int): 图像缩放尺寸，必须与 model.py 中的 input_size 保持一致，默认为 64。
        
    Returns:
        train_loader, test_loader, class_names
    """
    
    # 定义训练集的数据预处理管道
    # 为了增加模型的泛化能力，通常会在训练集中加入一些轻量级的数据增强
    train_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)), # 统一缩放到指定大小 (如 64x64)
        transforms.RandomHorizontalFlip(p=0.5),      # 50% 概率水平翻转图片 (猫狗翻转后还是猫狗)
        transforms.ToTensor(),                       # 将 PIL 图像转为 Tensor，并将像素值归一化到 [0.0, 1.0]
        # 标准化：使用 ImageNet 的均值和标准差，这有助于模型更快收敛
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
    ])

    # 定义测试集的数据预处理管道
    # 注意：测试集绝对不能做数据增强（如随机翻转），只能做缩放和归一化！
    test_transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 设置训练集和测试集的具体路径
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')

    # 使用 ImageFolder 自动加载数据集并赋予标签 (cats=0, dogs=1)
    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)

    # 获取类别名称映射，方便后续打印结果
    class_names = train_dataset.classes

    # 构建 DataLoader，用于在训练/测试时按批次 (batch) 喂数据
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,       # 训练时必须打乱数据顺序
        num_workers=2,      # 开启多进程加载数据，加快速度 (Windows上如果报错可以改为0)
        pin_memory=True     # 如果使用 GPU 训练，设为 True 可以加速数据向 GPU 传输
    )

    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,      # 测试时不需要打乱顺序
        num_workers=2,
        pin_memory=True
    )

    return train_loader, test_loader, class_names

