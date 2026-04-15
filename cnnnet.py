import cnnclass
import torch
import torch.nn as nn
import torchvision
import torch.utils.data as Data
import os

# 检查MNIST数据集是否存在，如果不存在则自动下载
def check_mnist_exists(data_path='./data/'):
    """检查MNIST数据集是否已下载"""
    mnist_path = os.path.join(data_path, 'MNIST')
    raw_path = os.path.join(mnist_path, 'raw')
    
    # 检查必要的文件是否存在
    required_files = [
        'train-images-idx3-ubyte',
        'train-labels-idx1-ubyte', 
        't10k-images-idx3-ubyte',
        't10k-labels-idx1-ubyte'
    ]
    
    # 如果MNIST目录不存在，需要下载
    if not os.path.exists(mnist_path):
        return False
    
    # 如果raw目录不存在，需要下载
    if not os.path.exists(raw_path):
        return False
    
    # 检查所有必需的文件是否存在
    for file in required_files:
        file_path = os.path.join(raw_path, file)
        if not os.path.exists(file_path):
            return False
    
    return True

# 根据数据集是否存在设置download参数
download_needed = not check_mnist_exists()

# 训练集，测试集数据读取
train_size = 64  # 每批读64张图
test_size = 24

# 直接加载本地已下载的 MNIST
train_data = torchvision.datasets.MNIST(
    root='./data/',       # 训练集文件夹
    train=True,            # True=训练集，False=测试集
    transform=torchvision.transforms.ToTensor(),
    download=download_needed,         # 自动检测是否需要下载
)
test_data = torchvision.datasets.MNIST(
    root='./data/',
    train=False,
    transform=torchvision.transforms.ToTensor(),
    download=download_needed,
)

# 打包成loader给模型训练用
train_loader = Data.DataLoader(
    dataset=train_data,
    batch_size=train_size,
    shuffle=True
)
test_loader = Data.DataLoader(
    dataset=test_data,
    batch_size=test_size,
    shuffle=False
)

print("训练集大小：", train_data.data.size())  # torch.Size([60000, 28, 28])
print("测试集大小：", test_data.data.size())  # torch.Size([10000, 28, 28])

CNN = cnnclass.cnn2fc1()
criterion = nn.CrossEntropyLoss()#损失函数
optimizer = torch.optim.Adam(CNN.parameters(), lr=0.001)#学习率0.001

EPOCHS = 10  # 训练轮数
for epoch in range(EPOCHS):
    CNN.train()  # 开启训练模式，Dropout生效
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        # 前向传播
        outputs = CNN(images)
        loss = criterion(outputs, labels)#计算损失

        # 反向传播
        optimizer.zero_grad()  # 梯度清零
        loss.backward()        # 反向传播
        optimizer.step()       # 更新参数

        # 统计训练损失和准确率
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    #统计每轮训练误差和准确率
    train_loss = running_loss / len(train_loader)
    train_acc = 100 * correct / total

    # 测试阶段
    CNN.eval()  # 开启评估模式,Dropout关闭
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():  # 关闭梯度计算
        for images, labels in test_loader:
            outputs = CNN(images)
            loss = criterion(outputs, labels)

            test_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_loss /= len(test_loader)
    test_acc = 100 * correct / total

    # 打印每轮结果
    print(f"Epoch [{epoch+1}/{EPOCHS}]")
    print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%\n")

#保存参数
torch.save(CNN.state_dict(), "mnist_cnn_params.pth")
