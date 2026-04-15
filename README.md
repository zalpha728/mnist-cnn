# mnist-cnn
基于CNN的手写数字识别
python版本  3.9.25

各文件作用：
data                    存放mnist数据集
cnnclass.py             神经网络类文件
cnnnet                  神经网络训练文件，如果没有mnist数据集，自动下载该数据集
                        将训练参数保存为mnist_cnn_params.pth
test.py                 测试文件，自动读取mnist_cnn_params.pth参数，生成画板方便测试