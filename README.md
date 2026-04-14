# HKUST edX MicroMasters - Course Projects

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

本项目收录了香港科技大学（HKUST）edX 微硕士课程（MicroMasters）的编程作业实现代码，旨在为学习大数据与机器学习相关课程的同学提供参考。

## 项目初衷

HKUST 的 edX 微硕士课程涵盖了大数据算法、机器学习等核心内容，每个模块都配有实践性很强的编程作业。创建本仓库的目的是：

1. **系统整理学习成果**：将课程中的编程实践代码化、文档化
2. **分享学习经验**：为后续学习该课程的同学提供实现思路和参考
3. **巩固知识理解**：通过代码实现加深对算法原理的理解

## 课程模块

### 1. Sample Sort (大数据排序算法)

**课程**: MSBD5003x - Algorithm Design for Big Data

**实现逻辑**:
- 基于 PySpark 实现了 Sample Sort 分布式排序算法
- 不依赖 Spark 内置的 `sortBy()` 或 `sortByKey()` 函数
- 核心步骤：采样 → 确定分割点 → 分区映射 → 分组洗牌 → 局部排序 → 结果合并
- 支持自定义分区数和采样因子，可对比不同参数下的性能表现

**使用方式**:
```bash
cd sample_sort_project
python sample_sort.py
```

**文件说明**:
- `sample_sort.py` - 核心实现，包含采样、分割、排序完整流程
- 支持性能测试：可对比不同采样因子 `s` 对执行效率的影响

---

### 2. Logistic Regression with Gradient Descent (逻辑回归)

**课程**: MSBD5005x - Machine Learning

**实现逻辑**:
- 使用梯度下降法（Gradient Descent）训练逻辑回归模型
- 实现回溯线搜索（Backtracking Line Search）自动选择学习率
- 采用 5 折交叉验证选择最优正则化参数 λ
- 针对 MNIST 数据集进行二分类（数字 3 vs 8）

**使用方式**:
```bash
cd logistic_regression_project

# 使用合成数据快速验证（无需下载 MNIST）
python demo.py

# 使用真实 MNIST 数据（需下载数据集）
python logistic_regression.py
```

**文件说明**:
- `logistic_regression.py` - 完整实现，包含交叉验证、梯度下降、模型评估
- `demo.py` - 合成数据演示脚本
- `report.md` - 详细的项目报告和算法分析

---

### 3. MinHashing for Document Similarity (文档相似度计算)

**课程**: MSBD5003x - Algorithm Design for Big Data

**实现逻辑**:
- 实现 MinHashing 算法用于近似 Jaccard 相似度计算
- 使用 3-shingles 对文档进行表示
- 对比精确 Jaccard 相似度与 MinHashing 近似结果的差异
- 分析不同哈希函数数量（50 vs 100）对准确性的影响

**使用方式**:
```bash
cd minihashing_project

# 下载 BBC Sport 数据集并解压到当前目录
# 下载地址: http://mlg.ucd.ie/datasets/bbc.html

python minihashing.py
```

**文件说明**:
- `minihashing.py` - MinHashing 算法实现
- `bbcsport/` - BBC Sport 数据集（需自行下载）
- `report.md` - 实验报告和结果分析

---

### 4. Neural Network Classification (神经网络分类)

**课程**: MSBD5005x - Machine Learning

**实现逻辑**:
- 实现前馈神经网络（Feedforward Neural Network）进行二分类
- 包含两种实现方式：
  - 自定义 NumPy 实现（教育用途）
  - scikit-learn MLPClassifier 实现（推荐用于实际应用）
- 支持交叉验证选择最优网络架构
- 处理类别型特征（年龄、性别、国家）的编码

**使用方式**:
```bash
cd neural_network_classification

# 使用 scikit-learn 实现（推荐）
python neural_network_sklearn.py

# 或使用自定义 NumPy 实现
python neural_network.py
```

**文件说明**:
- `neural_network_sklearn.py` - 基于 scikit-learn 的稳定实现
- `neural_network.py` - 自定义 NumPy 实现
- `firstData.txt` - 训练数据（3,018 样本）
- `secondData.txt` - 测试数据（2,006 样本）

## 环境依赖

各子项目依赖已在各自的 `requirements.txt` 中列出，主要包括：

```bash
# 通用依赖
numpy
pandas
matplotlib

# 大数据模块
pyspark

# 机器学习模块
scikit-learn
```

安装依赖：
```bash
pip install -r <project_folder>/requirements.txt
```

## 项目结构

```
.
├── README.md                           # 本文件
├── sample_sort_project/                # Sample Sort 实现
│   ├── sample_sort.py
│   ├── README.md
│   └── requirements.txt
├── logistic_regression_project/        # 逻辑回归实现
│   ├── logistic_regression.py
│   ├── demo.py
│   ├── report.md
│   ├── README.md
│   └── requirements.txt
├── minihashing_project/                # MinHashing 实现
│   ├── minihashing.py
│   ├── report.md
│   ├── README.md
│   └── bbcsport/                       # 数据集（需下载）
└── neural_network_classification/      # 神经网络实现
    ├── neural_network.py
    ├── neural_network_sklearn.py
    ├── firstData.txt
    ├── secondData.txt
    ├── predictions.txt
    ├── training_history.png
    ├── report.md
    └── README.md
```

## 学习建议

1. **先理解原理再看代码**：建议先完成课程的理论学习，理解算法原理后再参考实现
2. **动手实践**：建议先尝试自己实现，遇到困难再参考本仓库的代码
3. **对比分析**：不同实现方式（如自定义 vs 库函数）的对比有助于深入理解
4. **参数调优**：尝试修改超参数，观察对模型性能的影响

## 免责声明

本仓库代码仅供学习参考，请勿直接用于课程作业提交。建议在学习过程中：
- 理解代码逻辑后用自己的方式重新实现
- 添加自己的思考和优化
- 遵守课程的学术诚信规范

## 许可证

MIT License - 详见 [LICENSE](LICENSE) 文件

---

**Happy Learning!** 🎓

如有问题或建议，欢迎通过 GitHub Issues 交流讨论。
