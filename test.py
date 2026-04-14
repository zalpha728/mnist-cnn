import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageOps
import tkinter as tk
from tkinter import ttk
import numpy as np
import cnnclass

class DigitRecognizerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("手写数字识别")
        self.root.geometry("400x500")
        
        # 加载模型
        self.model = self.load_model()
        
        # 创建画板
        self.create_canvas()
        
        # 创建控制区域
        self.create_control_area()
        
        # 初始化绘图变量
        self.last_x = None
        self.last_y = None
        self.line_width = 15
        
    def load_model(self):
        """加载训练好的模型"""
        model = cnnclass.cnn2fc1()
        model.load_state_dict(torch.load("mnist_cnn_params.pth", map_location=torch.device('cpu')))
        model.eval()  # 设置为评估模式
        return model
    
    def create_canvas(self):
        """创建画板区域"""
        # 画板框架
        canvas_frame = ttk.Frame(self.root, padding="10")
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        # 画板标签
        ttk.Label(canvas_frame, text="请在下方画板中写入数字（0-9）", font=("Arial", 12)).pack(pady=(0, 10))
        
        # 创建画布
        self.canvas = tk.Canvas(canvas_frame, width=280, height=280, bg="white", cursor="cross")
        self.canvas.pack()
        
        # 绑定鼠标事件
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)
        
        # 创建清除按钮
        clear_btn = ttk.Button(canvas_frame, text="清除画板", command=self.clear_canvas)
        clear_btn.pack(pady=(10, 0))
        
        # 初始化图像
        self.image = Image.new("L", (280, 280), color=255)
        self.draw_image = ImageDraw.Draw(self.image)
    
    def create_control_area(self):
        """创建控制区域（确认按钮和数字输出框）"""
        control_frame = ttk.Frame(self.root, padding="20")
        control_frame.pack(fill=tk.X)
        
        # 按钮框架
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(side=tk.LEFT, padx=(0, 20))
        
        # 确认按钮
        self.confirm_btn = ttk.Button(
            button_frame, 
            text="确认", 
            command=self.predict_digit,
            width=10
        )
        self.confirm_btn.pack()
        
        # 输出框框架
        output_frame = ttk.Frame(control_frame)
        output_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # 标签
        ttk.Label(output_frame, text="识别结果:", font=("Arial", 12)).pack(anchor=tk.W)
        
        # 数字输出框（使用Label显示结果）
        self.result_var = tk.StringVar(value="等待识别...")
        self.result_label = ttk.Label(
            output_frame, 
            textvariable=self.result_var,
            font=("Arial", 12, "bold"),
            foreground="blue",
            background="lightgray",
            width=3,
            anchor=tk.CENTER
        )
        self.result_label.pack(pady=(5, 0), fill=tk.X)
        
        # 置信度显示
        self.confidence_var = tk.StringVar(value="")
        self.confidence_label = ttk.Label(
            output_frame,
            textvariable=self.confidence_var,
            font=("Arial", 10),
            foreground="green"
        )
        self.confidence_label.pack(pady=(5, 0))
    
    def start_draw(self, event):
        """开始绘图"""
        self.last_x = event.x
        self.last_y = event.y
    
    def draw(self, event):
        """绘图过程"""
        if self.last_x and self.last_y:
            # 在画布上绘制
            self.canvas.create_line(
                self.last_x, self.last_y, event.x, event.y,
                width=self.line_width, fill="black", capstyle=tk.ROUND, smooth=True
            )
            
            # 在图像上绘制
            self.draw_image.line(
                [self.last_x, self.last_y, event.x, event.y],
                fill=0, width=self.line_width
            )
            
            self.last_x = event.x
            self.last_y = event.y
    
    def stop_draw(self, event):
        """停止绘图"""
        self.last_x = None
        self.last_y = None
    
    def clear_canvas(self):
        """清除画板"""
        self.canvas.delete("all")
        self.image = Image.new("L", (280, 280), color=255)
        self.draw_image = ImageDraw.Draw(self.image)
        self.result_var.set("等待识别...")
        self.confidence_var.set("")
    
    def preprocess_image(self):
        """预处理图像以匹配MNIST格式"""
        # 1. 将图像转换为28x28大小
        img = self.image.resize((28, 28), Image.Resampling.LANCZOS)
        
        # 2. 转换为灰度并反转颜色（MNIST是白底黑字）
        img = ImageOps.invert(img)
        
        # 3. 转换为numpy数组并归一化
        img_array = np.array(img).astype(np.float32)
        
        # 4. 归一化到[0, 1]范围
        img_array = img_array / 255.0
        
        # 5. 添加批次和通道维度 (1, 1, 28, 28)
        img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
        
        return img_tensor
    
    def predict_digit(self):
        """预测数字"""
        try:
            # 预处理图像
            input_tensor = self.preprocess_image()
            
            # 进行预测
            with torch.no_grad():
                output = self.model(input_tensor)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)
                predicted_digit = torch.argmax(output).item()
                confidence = probabilities[predicted_digit].item() * 100
            
            # 显示结果
            self.result_var.set(str(predicted_digit))
            self.confidence_var.set(f"置信度: {confidence:.2f}%")
            
            # 显示每个数字的概率（可选，用于调试）
            print("各数字概率:")
            for i in range(10):
                print(f"数字 {i}: {probabilities[i].item()*100:.2f}%")
            
        except Exception as e:
            self.result_var.set("错误")
            self.confidence_var.set(f"预测失败: {str(e)}")
            print(f"预测错误: {e}")

def main():
    root = tk.Tk()
    app = DigitRecognizerApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
