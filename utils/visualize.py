import matplotlib.pyplot as plt
import os


class TrainingVisualizer:
    def __init__(self, save_dir="./resuls/logs"):
        """
        初始化可视化工具。
        注意：这里的路径严格使用了你项目中的拼写 'resuls/logs'。
        """
        self.save_dir = save_dir
        # 如果目录不存在，自动创建
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 用于存储每个 Epoch 的数据
        self.train_losses = []
        self.test_losses = []
        self.train_accs = []
        self.test_accs = []

    def update(self, train_loss, test_loss, train_acc, test_acc, epoch):
        """
        更新数据并绘制最新的曲线图保存。
        """
        # 记录数据
        self.train_losses.append(train_loss)
        self.test_losses.append(test_loss)
        self.train_accs.append(train_acc)
        self.test_accs.append(test_acc)
        
        # 触发画图
        self._plot_and_save(epoch)

    def _plot_and_save(self, epoch):
        """
        内部方法：使用 matplotlib 画图并保存到硬盘。
        """
        epochs = range(1, len(self.train_losses) + 1)
        
        # 设置画布大小
        plt.figure(figsize=(12, 5))

        # 1. 绘制 Loss 曲线 (左图)
        plt.subplot(1, 2, 1)
        plt.plot(epochs, self.train_losses, 'b-o', label='Train Loss')
        plt.plot(epochs, self.test_losses, 'r-s', label='Test Loss')
        plt.title('Training and Test Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)

        # 2. 绘制 Accuracy 曲线 (右图)
        plt.subplot(1, 2, 2)
        plt.plot(epochs, self.train_accs, 'b-o', label='Train Accuracy')
        plt.plot(epochs, self.test_accs, 'r-s', label='Test Accuracy')
        plt.title('Training and Test Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True)

        # 调整布局并保存
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, 'training_curve.png')
        plt.savefig(save_path)
        plt.close() # 关闭画布，防止内存泄漏
        
        print(f"📊 训练曲线已更新并保存至: {save_path}")