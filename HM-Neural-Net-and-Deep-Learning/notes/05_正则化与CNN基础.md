# 05 正则化与 CNN 基础

> **对应课程**：黑马《神经网络与深度学习》Day05–Day06（分P 69–91）
> **覆盖内容**：正则化（L1 / L2 / Dropout / BN）· 手机价格分类案例 · 图像基础知识 · CNN 卷积层 · 池化层
> **整理日期**：2026-10-15

---

## 正则化方法

### 什么是正则化

- 防止模型过拟合(训练集效果好, 测试集效果差), 提高模型泛化能力
- 一种防止过拟合, 提高模型泛化能力的策略
  - L1正则: 需要通过手动写代码实现  
  - L2正则: SGD(weight_decay=)
  - dropout
  - BN

###  Dropout正则化

- 让神经元以p概率随机死亡, 每批次样本训练模型时, 死亡的神经元都是随机, 防止预测结果受某个神经元影响(防止过拟合)

- p概率->[0.2, 0.5], 简单模型概率低, 复杂模型概率高

- 不失活的神经元计算结果除以(1-p), 让训练时输出结果和测试时(dropout不生效)结果一致

  - 训练模型 -> model.train()
  - 测试模型 -> model.eval()

- dropout是在激活层后使用

  ```python
  import torch
  import torch.nn as nn
    
  # dropout随机失活: 每批次样本训练时,随机让一部分神经元死亡,防止一些特征对结果影响大(防止过拟合)
  def dm01():
  	# todo:1-创建隐藏层输出结果
  	# float(): 转换成浮点类型张量
  	t1 = torch.randint(low=0, high=10, size=(1, 4)).float()
  	print('t1->', t1)
  
  	# todo:2-进行下一层加权求和计算
  	linear1 = nn.Linear(in_features=4, out_features=4) #参1：输入特征维度；参2：输出特征维度
  	l1 = linear1(t1)
  	print('l1->', l1)
  
  	# todo:3-进行激活值计算
  	output = torch.relu(l1) #可以自己尝试一下sigmoid。对输入值进行激活函数的处理。ReLU会将负值直接置为0（相当于让神经元死亡），如果DropOut直接kill这个神经元，那么结果层面看不出来该神经元是DropOut策略导致的。
  	print('output->', output)
  
  	# todo:4-对激活值进行dropout处理——训练阶段
  	# p: 失活概率
  	dropout = nn.Dropout(p=0.4) #每个神经元有40%的概率被kill。
  	d1 = dropout(output)
  	print('d1->', d1)
    
  if __name__ == '__main__':
  	dm01()
  ```

### 批量归一正则化(Batch Normalization)

- 2015年谷歌提出的。
- 计算每个batch样本的均值和标准差, 利用均值和标准差计算出标准化的值
- 每个batch的均值和标准差都不一样, 会引入噪声样本数据, 降低训练模型效果(防止过拟合)
- 引入两个自学习的γ和β参数, 让每层的样本分布不一样(每层的激活函数可以不一样)
- 加速模型训练效果, 数据分布越均匀, 加权求和结果落入到合理区间(导数最大)
- 训练时进行标准化, 测试时不进行标准化

  ```python
  """
  nn.BatchNorm1d(): 处理一维样本, 每批样本数最少是2个, 否则无法计算均值和标准差
  nn.BatchNorm2d(): 处理二维样本, 图像(每个通道由二维矩阵组成), 计算二维矩阵每列均值和标准差
  nn.BatchNorm3d(): 处理三维样本, 视频
  """
  import torch
  import torch.nn as nn
  
  def dm01():  # 定义函数，处理二维数据
  
  	# todo:1-创建图像样本数据集 2个通道,每个通道3*4列特征图, 卷积层处理的特征图样本
  	# 数据集只有1张图像, 图像是由2个通道组成, 每个通道由3*4像素矩阵
  	input_2d = torch.randn(size=(1, 2, 3, 4))
  	print('input_2d->', input_2d)
  
  	# todo:2-创建BN层, 标准化 ->一定是在激活函数前进行标准化
  	# 参1: 输入样本的通道数（特征数）；# 参2eps: 小常数, 避免除0；参3momentum: 指数移动加权平均值；参4affine: 默认True, 引入可学习的γ和β参数
  	bn2d = nn.BatchNorm2d(num_features=2, eps=1e-5, momentum=0.1, affine=True)
  	ouput_2d = bn2d(input_2d)
  	print('ouput_2d->', ouput_2d)
  

  def dm02():   # 定义函数，处理一维数据
  	#1. 创建样本数据集
  	input_1d = torch.randn(size=(2, 2))
  
  	#2. 创建线性层
  	linear1 = nn.Linear(in_features=2, out_features=4)
  	l1 = linear1(input_1d)  #对数据进行线性处理
  	print('l1->', l1)
  
  	#3. 创建BN层
  	bn1d = nn.BatchNorm1d(num_features=4) #因为线性处理结果是4个维度，因此BN层也需要有4个
  
  	#4. 对线性层的结果进行标准化处理
  	output_1d = bn1d(l1)
  	print('output_1d->', output_1d)
    
  if __name__ == '__main__':
  	# dm01()
  	dm02()
  ```

## 手机价格分类案例

### 案例需求

- 分类问题：基于手机的20个特征，预测手机的价格区间（0,1,2,3 四个区间）
- 实现步骤
  - 1.准备数据集 -> 数据集分割, 转换成张量数据集
  - 2.构建神经网络模型 -> 继承nn.module
  - 3.模型训练
  - 4.模型测试评估

### 构建张量数据集

```python
# 导入相关模块
import torch 									#PyTorch框架，封装了张量的各种操作	
from torch.utils.data import TensorDataset 		#数据结对象。 数据-> Tensor -> 数据集 -> 数据加载器
from torch.utils.data import DataLoader			#数据加载器
import torch.nn as nn							#神经网络的各种操作
from torchsummary import summary				#模型结构可视化		
import torch.optim as optim						#优化器
from sklearn.model_selection import train_test_split #训练集和测试集划分
import numpy as np								#数组（矩阵）操作
import pandas as pd								#数据处理
import time										#时间模块

# todo:1-定义函数，构建数据集
def create_dataset():
    print('===========================构建张量数据集对象===========================')
	# todo:1-1 加载csv文件数据集
	data = pd.read_csv('data/手机价格预测.csv')
	print('data.head()->', data.head())
	print('data.shape->', data.shape)  #（2000， 21）2000行，21列。

	# todo:1-2 获取x特征列 和 y标签列
	x, y = data.iloc[:, 0:-1], data.iloc[:, -1]  	# iloc属性 下标取值

	# todo:1-3 特征列数据转为浮点型
	x = x.astype(np.float32) 	# 将特征列转换成浮点类型。y不需要，因为只有4个类别。
	print('x->', x.head())
	print('y->', y.head())

	# todo:1-4 数据集分割 8:2
	#参1：特征；参2：标签；参3：测试集所占比例；参4：随机种子;参5：样本的分布（即根据y的类别抽取数据）
	x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8, random_state=88, stratify = y) 

	# todo:1-5 原始数据集转换成张量数据集
	# x_train,y_train类型是df对象, df不能直接转换成张量对象
	# x_train.values():获取df对象的数据值, 得到numpy数组
	# torch.tensor(): numpy数组对象转换成张量对象
	train_dataset = TensorDataset(torch.tensor(x_train.values), torch.tensor(y_train.values))
	test_dataset = TensorDataset(torch.tensor(x_test.values), torch.tensor(y_test.values))

	# todo:1-6 返回训练数据集, 测试数据集, 特征数, 类别数
	# shape->(行数, 列数) [1]->元组下标取值。 此处返回x.shape[1]用来表示输入特征的数量20个，对应20个神经元。
	# np.unique()->去重 len()->去重后的长度。此处表示y标签的去重后的类别数
	print('x.shape[1]->', x.shape[1])
	print('len(np.unique(y)->', len(np.unique(y)))

	return train_dataset, test_dataset, x.shape[1], len(np.unique(y))

# todo:2-构建神经网络分类模型
class PhonePriceModel(nn.Module):
	print('===========================构建神经网络分类模型===========================')
	# todo:2-1 构建神经网络  __init__()
	def __init__(self, input_dim, output_dim):
		# 继承父类的构造方法
		super().__init__()
		# 搭建第一层隐藏层
		self.linear1 = nn.Linear(in_features=input_dim, out_features=128)
		# 搭建第二层隐藏层
		self.linear2 = nn.Linear(in_features=128, out_features=256)
		# 输出层
		self.output = nn.Linear(in_features=256, out_features=output_dim)

	# todo:2-2 前向传播方法
	def forward(self, x):
		# 第一层隐藏层计算：加权求和 + relu激活函数
		x = torch.relu(input=self.linear1(x))
		# 第二层隐藏层计算：加权求和 + relu激活函数
		x = torch.relu(input=self.linear2(x))
		# x = torch.softmax(self.output(x), dim =1) # 正常写法，但是此处不需要softmax激活函数计算，因为后续创建损失函数时CrossEntropyLoss=softmax+损失计算
		output = self.output(x)
		return output

# todo:3-模型训练
def train(train_dataset, input_dim, class_num):
	print('===========================模型训练===========================')
	# todo:3-1 创建数据加载器 批量训练。参1：训练数据集1600条；参2：每批次的数据条数；参3：是否打乱数据。
	dataloader = DataLoader(dataset=train_dataset, batch_size=8, shuffle=True)

	# todo:3-2 创建神经网络分类模型对象, 初始化w和b
	model = PhonePriceModel(input_dim=input_dim, output_dim=class_num)
	print("======查看模型参数w和b======")
	for name, parameter in model.named_parameters():
		print(name, parameter)

	# todo:3-3 创建损失函数对象 多分类交叉熵损失 = softmax + 损失计算
	criterion = nn.CrossEntropyLoss()

	# todo:3-4 创建优化器对象 SGD
	optimizer = optim.SGD(params=model.parameters(), lr=0.001)  #优化：也可以用adam训练测试一下

	# todo:3-5 模型训练 min-batch 随机梯度下降
	epochs = 50   # 定义变量，训练轮数
	for epoch in range(epochs):
		total_loss = 0.0			# 定义变量统计每次训练的损失值
		batch_num = 0		  	 	# 定义变量统计训练batch数
		start = time.time()			# 训练开始的时间

		for x, y in dataloader:		# 开始批次训练
			model.train()  			# 切换模型模式
			y_pred = model(x)		# 模型预测 y预测值，这里可以打印查看预测结果
			loss = criterion(y_pred, y)		# 计算损失值，这里可以打印查看损失值
			optimizer.zero_grad()			# 梯度清零
			loss.backward()					# 计算梯度
			optimizer.step()				# 更新参数 梯度下降法

			total_loss += loss.item() # 累加损失值，将本轮的每批次（16条）的平均损失累加起来；item(): 获取标量张量的数值
			batch_num += 1  #批次数量，方便计算平均损失
		# 打印损失变换结果
		print(f'epoch:{epoch+1}; loss: {total_loss / batch_num:.4f}, time:{time.time() - start:.2f}s)

	# todo:3-6 模型参数保存：将模型参数(权重矩阵、偏置矩阵)保存到字典, 再将字典保存到文件。不需要保存模型本身，只要知道模型参数即可复原模型。
	#print(f'\n\n模型的参数信息：{model.state_dict()}\n\n')
	torch.save(model.state_dict(), './model/phone.pth') #pth，pkl, pickle格式都可以，一样。

# todo:4-模型测试及评估
def model_test(test_dataset, input_dim, output_dim):  #python中的test是特殊函数，最好定义时候不要直接使用test
	# todo:4-1 创建神经网络分类模型对象
	model = PhonePriceModel(input_dim, output_dim)
	# todo:4-2 加载训练模型的参数字典
	model.load_state_dict(torch.load(f='./model/phone.pth'))
	# todo:4-3 创建测试集数据加载器
	# shuffle: 不需要为True, 预测, 不是训练。参1：训练数据集400条；参2：每批次的数据条数；参3：是否打乱数据。
	test_loader = DataLoader(dataset=test_dataset, batch_size=8, shuffle=False)
	# todo:4-4 定义变量, 记录预测正确样本的个数
	correct = 0
	# todo:4-5 按batch进行预测
	for x, y in dataloader:
		model.eval() 			# 切换模型模式为预测模式。evaluate。
		y_pred = model(x) 		# 模型预测 y预测值 -> 输出层的加权求和值
		#print('y_pred->', y_pred) #[[0分类概率，1分类概率，2分类概率，3分类概率],[...]...]
		# 根据加权求和值得到类别, argmax() 函数会返回最大值对应的索引下标，那么就对应y的标签 y->0,1,2,3
		y_pred = torch.argmax(y_pred, dim=1)		# dim=1:逐行处理, 一个样本一个样本
		#print('y_pred->', y_pred) #此时打印的y_pred是真正需要的预测结果：[第1条数据的预测分类，...]
		print(f'y:{y}') 		# 查看y的真实值
 
		print((y_pred == y).sum()) 		# 对布尔值求和, True->1 False->0
		correct += (y_pred == y).sum()
		print('correct->', correct)

	# 计算预测精度 准确率
	print(f'准确率: {correct.item() / len(test_dataset):.5f}')

if __name__ == '__main__':
	# 1. 准备数据集
	train_dataset, valid_dataset, input_dim, class_num = create_dataset() 	# 创建张量数据集对象，并用4个变量来接收返回值

	# 2. 构建神经网络模型
	model = PhonePriceModel(input_dim=input_dim, output_dim=class_num)	# 创建模型对象

	# 计算模型参数
	# 参1：模型对象；参2：输入数据的形状（批次大小=16，输入特征数input_dim）：每批16条，每条20个特征。
	summary(model, input_size=(16, input_dim))

	#3. 模型训练
	train(train_dataset=train_dataset, input_dim=input_dim, class_num=class_num)

	#4. 模型评估
	model_test(test_dataset, input_dim, output_dim)
```

### 神经网络性能优化

- 输入层数据进行标准化
- 神经网络层数增加, 神经元个数增加
- 梯度下降优化方法由SGD调整为Aam
- 学习率由1e-3调整为1e-4
- 正则化
- 增加训练轮数
- ...

##  图像基础知识

### 3.1 图像概念

- 计算机中图像分类表示
  - 二值图像 1通道(1个二维矩阵) 像素值:0或1
  - 灰度图像 1通道 像素值:0-255
  - 索引图像 1通道 索引值->RGB二维矩阵行下标 彩色图像 像素值:0-255
  - RGB真彩色图像(最常用) 3通道(3个二维矩阵) R G B三个二维矩阵 像素值:0-255

###  图像加载

```python
import numpy as np
import matplotlib.pyplot as plt
import torch

# 创建全黑和全白图片
def dm01():
	#1.定义全黑图片：接近0越黑，接近255越白
	# HWC（高 宽 通道）: 200, 200, 3创建3通道二维矩阵, 黑色 0像素点
	img1 = np.zeros(shape=(200, 200, 3)) #200个，200行3列的全0矩阵
	#print('img1->', img1)
	#print('img1.shape->', img1.shape)

	#展示图像
	plt.imshow(img1)
	plt.show()

	#2. 定义全白图片
    # 放到全连接层就是 200*200*3=120000个特征值的一维向量
	img2 = torch.full(size=(200, 200, 3), fill_value=255)
	#print('img2->', img2)
	#print('img2.shape->', img2.shape)

	# 展示图像
	plt.imshow(img2)
	plt.show()

def dm02():
	#1. 加载图片
	img1 = plt.imread(fname='./data/img.jpg') #24bit，就是3通道，每个通道8bit，1字节。imread读取图像，获取HWC
	print('img1->', img1)
	print('img1.shape->', img1.shape)

	#2. 保存图像
	plt.imsave('./data/img1.jpg', img1) #本质上保存的是HWC的数据。如果换成png，就是32bit，4通道。imsave保存图像HWC数据
	# 展示图像
	plt.imshow(img1)  #展示图像
	plt.show()

if __name__ == '__main__':
	# dm01()
	dm02()
```

## 卷积神经网络(CNN)介绍

### 什么是CNN

- 包含卷积层,池化层以及全连接层的神经网络计算模型
- 组成
  - 卷积层: 提取图像特征图
  - 池化层: 降维, 减少特征图的特征值, 减少模型参数
  - 全连接层: 进行预测, 只能接受二维数据集, 1个样本就是1维向量
    - 将池化层的特征图(1张图像)转换成一维 `200*200*3->120000个特征值`

### CNN应用场景

- 图像分类；最常见的应用，例如图片识别中的物体类别
- 目标检测：检测图像中物体的位置和类别
- 图像分割：将图像分成多个领域，用于语义分割
- 人脸识别：识别图像人脸，例如面部解锁
- 医学图像分析：检测医学图像异常，例如癌症预测、骨折检测等
- 自动驾驶：识别交通标识、车辆、行人等
- ...

## 卷积层

> 作用: 提取特征图

### 卷积计算

> 卷积计算等同于线性层加权求和计算

- 通过带有权重的卷积核和图像的特征值进行点乘运算, 得到新特征图上的一个特征值
- 卷积核/滤波器 -> 带有权重参数的神经元
- w1x1 + w2x2 + .... + b

  - w1->卷积核一个权重参数
  - x1->特征图的一个特征值(像素点)

  ![1737367789548](assets/卷积计算示例.png)

### Padding(填充)

- 在原图像特征图周围补充特征值(默认补0)
- 作用
  - 使新特征图和原特征图形状保持一致
  - 减少边缘特征值信息丢失问题
    - 未padding, 边缘特征值只参与一次计算, 经过padding后, 边缘特征值参与多次计算
- 实现方式
  - 不进行padding处理: 新特征图比原图像特征图小
  - same padding: 原图像特征图形状和新特征图形状一致
  - full padding: 新特征图形状比原图像特征图大, 新增特征

### Stride(步长)

- stride指卷积核(神经元)在特征图上滑动的步伐 默认1
- 作用:
  - 减少计算量
  - 减少特征, 新特征图特征值减少(降维)
- 一般默认1, 可以设置2或4
- 原图像特征图`5*5`, stride=1->新特征图`3*3`, stride=2->新特征图`2*2`

### 多通道卷积计算

- RGB彩色图像是由3个通道组成 -> 3个二维矩阵, 每个矩阵分别代表R/G/B
- 卷积核通道数和原图像通道数一致
- 卷积计算 -> 对应通道二维矩阵进行卷积计算, 将每个通道卷积计算的结果加到一起, 得到新特征图的一个特征值
- 新特征图是1个二维矩阵, 不是3个二维矩阵

### 多卷积核卷积计算

- 有多少个卷积核就是有多少个神经元, 就会提取到多少个二维的特征图

### 特征图大小计算

- N = (W-F+2P)/S + 1
- N: 新特征图高或宽
- W: 原特征图高或宽
- F: 卷积核高或宽
- P: padding值
- S: stride值
- N如果为小数, 向下取整, 内部封装floor函数

### 卷积层API使用

```python
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

"""
in_channels:原图像的通道数,RGB彩色图像是3
out_channels:卷积核/神经元个数 输出的新图像是由n个通道的二维矩阵组成
kernel_size:卷积核形状 (3,3) (3,5)
stride:步长 默认为1
padding:填充圈数 默认为0  1  same->stride=1  2,3...
nn.Conv2d(in_channels=,out_channels=,kernel_size=,stride=,padding=)
"""

def dm01():   #定义函数，完成图像的加载、卷积、特征图可视化操作
	# todo:1-加载RGB彩色图像 (H,W,C)
	img = plt.imread(fname='data/img.jpg')  #加载图像
	#print('img.shape->', img.shape)			#打印图片信息（640,640,3）

	# todo:2-将图像的形状(H,W,C)转换成(C,H,W)，将3通道放在前面。使用permute()方法
	img2 = torch.tensor(data=img, dtype=torch.float32).permute(dims=(2, 0, 1))
	print(f'img2->{img2};img2.shape->{img2.shape}')

	# todo:3-将这张图像保存到数据集中 (batch_size,C,H,W)  unsqueeze()方法
	# 数据集只有一个样本
	img3 = img2.unsqueeze(dim=0) #增加一个维度，从CHW->(1,C,H,W),表示1张3通道的640*640像素的图。

	# todo:4-创建卷积层对象, 提取特征图。参1：输入图像的通道数；参2：几个特征图；参3：卷积核大小：参4：步长；参5：填充。实际开发中，主要写这一步代码。
	conv = nn.Conv2d(in_channels=3,
					 out_channels=4,
					 kernel_size=3, # 也可以写为（3,3）
					 stride=2,
					 padding=0)
	conv_img = conv(img3)  #卷积计算，得到特征图。
	print('conv_img->', conv_img)
	print('conv_img.shape->', conv_img.shape)

	# todo:5-查看提取到的4个特征图
	img4 = conv_img[0]	# 获取特征图中第一张图像（此处打印结果是CHW，需要转换为HWC）
	img5 = img4.permute(1, 2, 0) 	# 转换形状 (H,W,C)->(319,319,4)
	print(f'img5->{img5};img5.shape->{img5.shape}') 	# img5->(H,W,C)->(4,319,319)

	# todo:6-img5[:, :, 0]->第1个通道的二维矩阵特征图 第一个特征图
	feature1 = img5[:, :, 0].detach().numpy() # 第0通道（即第一个）319*319像素图。通道数据范围为（0,3），分别输出4张图。
	plt.imshow(feature1)
	plt.show()

if __name__ == '__main__':
	dm01()
```

## 池化层

> 池化层没有神经元参与, 只是实现降维, 不进行特征提取

### 池化计算

- 卷积层提取到的特征图进行降维操作
- 最大池化 -> 二维矩阵中最大的特征作为输出特征
- 平均池化 -> 二维矩阵中平均特征值作为输出特征

###  多通道池化计算

- 池化只在高和宽维度计算, 通道维度不参与池化
- 卷积层提取到的特征图像有多少通道, 经过池化后还是多少通道

### 池化层API使用

```python
import torch
import torch.nn as nn

"""
最大池化
kernel_size:窗口形状大小, 不是神经元形状大小, 池化层没有神经元参与
nn.MaxPool2d(kernel_size=, stride=, padding=)
平均池化
nn.AVGPool2d(kernel_size=, stride=, padding=)
"""

# 单通道卷积层特征图池化
def dm01():
	# 创建一个1通道的3*3二维矩阵, 一张特征图,维度为（1,3,3）
	inputs = torch.tensor([[[0, 1, 2], [3, 4, 5], [6, 7, 8]]], dtype=torch.float)
	print('inputs->', inputs)
	print('inputs.shape->', inputs.shape)

	#2. 创建池化层
	# kernel_size: 窗口的形状大小
	pool1 = nn.MaxPool2d(kernel_size=(2, 2), stride=1, padding=0)  #最大池化
	outputs = pool1(inputs)  # （1,2,2）
	print('outputs->', outputs)
	print('outputs.shape->', outputs.shape)

	pool2 = nn.AvgPool2d(kernel_size=(2, 2), stride=1, padding=0)  #平均池化
	outputs = pool2(inputs)  # （1,2,2）
	print('outputs->', outputs)
	print('outputs.shape->', outputs.shape)

# 多通道卷积层特征图池化
def dm02():
	#1.创建一个size(3,3,3)即代表3个通道的3*3的二维矩阵
	inputs = torch.tensor([[[0, 1, 2], [3, 4, 5], [6, 7, 8]],
						   [[10, 20, 30], [40, 50, 60], [70, 80, 90]],
						   [[11, 22, 33], [44, 55, 66], [77, 88, 99]]], dtype=torch.float)
	#2. 创建池化层 （与上面单通道池化一样）
	# kernel_size: 窗口的形状大小
	pool1 = nn.MaxPool2d(kernel_size=(2, 2), stride=1, padding=0)
	outputs = pool1(inputs)
	print('outputs->', outputs)
	print('outputs.shape->', outputs.shape)

	pool2 = nn.AvgPool2d(kernel_size=(2, 2), stride=1, padding=0)
	outputs = pool2(inputs)
	print('outputs->', outputs)
	print('outputs.shape->', outputs.shape)

if __name__ == '__main__':
	# dm01()
	dm02()
```
