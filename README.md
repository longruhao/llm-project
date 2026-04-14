```markdown
# 大模型开发基础与项目实战

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.30%2B-green)](https://huggingface.co/transformers/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

本项目是一个 comprehensive 的大语言模型(LLM)学习与实战项目，涵盖了从提示词工程、模型微调到知识库问答和Agent应用的完整技术栈。项目包含多个实战案例，适合希望系统学习大模型开发的开发者。

## 📚 项目特点

- ✅ **系统化学习路径**: 从基础提示词工程到高级微调技术
- ✅ **多模型支持**: GPT-2、BERT、ChatGLM2等主流模型
- ✅ **实战导向**: 每个模块都包含完整的代码实现
- ✅ **中文优化**: 针对中文场景的优化和案例
- ✅ **易于扩展**: 模块化设计，便于添加新功能

## 🗂️ 项目结构

```

llm_project/
├── code/
│   ├── 00-metric/              # 评估指标实现
│   │   ├── 01-bleu.py         # BLEU评分
│   │   ├── 02-rouge.py        # ROUGE评分
│   │   └── 03-PPL.py          # 困惑度计算
│   │
│   ├── 01-prompt_engineering/  # 提示词工程
│   │   ├── finance_classify.py       # 金融文本分类
│   │   ├── finance_ie.py             # 金融信息抽取
│   │   └── finance_text_matching.py  # 金融文本匹配
│   │
│   ├── 02-Gpt2_Chatbot/        # GPT-2聊天机器人
│   │   ├── data_preprocess/   # 数据预处理
│   │   ├── gpt2/              # GPT-2模型配置
│   │   ├── templates/         # Web界面模板
│   │   ├── app.py             # Flask应用
│   │   ├── train.py           # 模型训练
│   │   └── interact.py        # 交互式对话
│   │
│   ├── 03-Bert_fintuning/     # BERT微调
│   │   ├── P-Tuning/         # P-Tuning实现
│   │   ├── PET/              # PET方法实现
│   │   └── 预训练模型/        # BERT预训练模型(需下载)
│   │
│   └── 04-chatglm_lora/      # ChatGLM LoRA微调
│       ├── data_handle/      # 数据处理
│       ├── utils/            # 工具函数
│       ├── train.py          # LoRA训练
│       └── inference.py      # 推理脚本
│
├── weights/                   # 模型权重(需单独下载)
│   └── chatglm2-6b-int4/     # ChatGLM2-6B INT4量化版
│
├── requirements.txt           # Python依赖
└── README.md                  # 项目说明
```
## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.7+ (GPU训练推荐)
- 8GB+ RAM (CPU推理)
- 16GB+ VRAM (GPU训练)

### 安装步骤

1. **克隆项目**
```
bash
git clone https://github.com/YOUR_USERNAME/llm_project.git
cd llm_project
```
2. **创建虚拟环境**
```
bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```
3. **安装依赖**
```
bash
pip install -r requirements.txt
```
4. **下载预训练模型**

由于模型文件较大，需要单独下载：

**ChatGLM2-6B-INT4:**
```
python
# 方式1: 使用HuggingFace
from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained("THUDM/chatglm2-6b-int4", trust_remote_code=True)
model = AutoModel.from_pretrained("THUDM/chatglm2-6b-int4", trust_remote_code=True)

# 方式2: 使用ModelScope(国内推荐)
from modelscope import snapshot_download
model_dir = snapshot_download('ZhipuAI/chatglm2-6b-int4')
```
将下载的模型放入 `weights/chatglm2-6b-int4/` 目录。

## 📖 模块详解

### 1️⃣ 评估指标 (00-metric)

实现常用的NLP评估指标：

- **BLEU**: 机器翻译质量评估
- **ROUGE**: 文本摘要质量评估
- **PPL (Perplexity)**: 语言模型困惑度

**使用示例:**
```
python
from code.00-metric.01-bleu import calculate_bleu

reference = ["这是一个参考句子"]
candidate = "这是一个候选句子"
score = calculate_bleu(reference, candidate)
print(f"BLEU Score: {score}")
```
### 2️⃣ 提示词工程 (01-prompt_engineering)

展示如何使用提示词进行零样本/少样本学习：

- **金融文本分类**: 将金融新闻分类到不同类别
- **信息抽取**: 从文本中提取关键信息
- **文本匹配**: 判断文本相似度

**运行示例:**
```
bash
cd code/01-prompt_engineering
python finance_classify.py
```
### 3️⃣ GPT-2聊天机器人 (02-Gpt2_Chatbot)

基于GPT-2的医疗领域聊天机器人：

**特性:**
- 支持Flask Web界面
- 医疗对话数据训练
- 自定义词汇表
- 保存/加载模型

**训练模型:**
```
bash
cd code/02-Gpt2_Chatbot
python train.py
```
**启动Web服务:**
```
bash
python app.py
# 访问 http://localhost:5000
```
**交互式对话:**
```
bash
python interact.py
```
### 4️⃣ BERT微调 (03-Bert_fintuning)

两种先进的参数高效微调方法：

#### P-Tuning
- 连续提示学习
- 仅训练少量参数
- 适用于小样本场景

**训练:**
```
bash
cd code/03-Bert_fintuning/P-Tuning
python train.py
```
#### PET (Pattern-Exploiting Training)
- 模式利用训练
- 结合人工设计的模式
- 提升少样本学习效果

**训练:**
```
bash
cd code/03-Bert_fintuning/PET
python train.py
```
### 5️⃣ ChatGLM LoRA微调 (04-chatglm_lora)

使用LoRA技术对ChatGLM2进行高效微调：

**特性:**
- 低秩适配(LoRA)
- P-Tuning v2支持
- 混合精度训练
- 梯度检查点优化显存

**训练:**
```
bash
cd code/04-chatglm_lora
python train.py
```
**推理:**
```
bash
python inference.py
```
## 📊 数据准备

### 数据格式说明

**ChatGLM LoRA训练数据格式 (`dataset.jsonl`):**
```
json
{
  "content": "用户输入的问题或指令",
  "summary": "期望的模型回答"
}
```
**GPT-2训练数据格式 (`medical_train.txt`):**
```

问: 感冒了怎么办?
答: 建议多休息，多喝水...

问: 头痛的原因有哪些?
答: 头痛可能由多种原因引起...
```
### 准备自己的数据

1. 按照上述格式准备数据
2. 将数据文件放入对应模块的 `data/` 目录
3. 更新配置文件中的数据路径

## ⚙️ 配置说明

各模块的主要配置参数：

### ChatGLM LoRA配置 (`glm_config.py`)
```
python
pre_model = "path/to/chatglm2-6b-int4"  # 预训练模型路径
use_lora = True                          # 是否使用LoRA
lora_rank = 8                            # LoRA秩
learning_rate = 2e-5                     # 学习率
epochs = 10                              # 训练轮数
batch_size = 4                           # 批次大小
```
### GPT-2配置 (`parameter_config.py`)
```
python
train_file = "data/medical_train.txt"    # 训练数据
valid_file = "data/medical_valid.txt"    # 验证数据
epochs = 100                             # 训练轮数
learning_rate = 1e-4                     # 学习率
```
## 🎯 使用场景

- 📚 **学习研究**: 系统学习大模型开发技术
- 🔬 **实验探索**: 尝试不同的微调和提示词策略
- 💼 **项目原型**: 快速构建LLM应用原型
- 🎓 **教学演示**: 用于大模型相关课程教学

## 📝 常见问题

### Q1: 显存不足怎么办?

**解决方案:**
1. 使用量化模型(INT4/INT8)
2. 减小batch_size
3. 启用梯度检查点
4. 使用LoRA等参数高效方法
5. 使用CPU推理(速度较慢)

### Q2: 如何更换为自己的数据?

1. 按照数据格式说明准备数据
2. 修改配置文件中的数据路径
3. 重新训练或微调模型

### Q3: 模型下载慢怎么办?

**使用国内镜像:**
```
python
# ModelScope(阿里)
from modelscope import snapshot_download
model_dir = snapshot_download('ZhipuAI/chatglm2-6b-int4')

# HuggingFace镜像
export HF_ENDPOINT=https://hf-mirror.com
```
### Q4: Windows下训练出错?

确保安装了Visual C++ Build Tools:
```
bash
# 或使用conda安装
conda install pytorch torchvision torchaudio cpuonly -c pytorch
```
## 🔧 依赖说明

主要依赖包及其版本见 `requirements.txt`。核心依赖：

- **transformers**: HuggingFace Transformers库
- **torch**: PyTorch深度学习框架
- **peft**: 参数高效微调库
- **langchain**: LLM应用开发框架
- **gradio/streamlit**: Web界面构建

## 📄 License

本项目采用 MIT License。详见 [LICENSE](LICENSE) 文件。

## 🙏 致谢

- [ChatGLM2-6B](https://github.com/THUDM/ChatGLM2-6B) - 智谱AI
- [HuggingFace Transformers](https://huggingface.co/transformers/)
- [LangChain](https://python.langchain.com/)
- [PEFT](https://github.com/huggingface/peft)

## 📧 联系方式

如有问题或建议，欢迎提Issue或PR！

---

**⭐ 如果这个项目对你有帮助，请给个Star！**
```
