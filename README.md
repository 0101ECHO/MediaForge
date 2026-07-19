# MediaForge - AI 多媒体内容生成平台

> **从主题输入到图文视频成品**的自动化 AI 创作管线

## 项目概述

MediaForge 是一个基于 **LangGraph 多智能体工作流** 的 AI 多媒体内容生成平台。用户只需输入一个主题，系统即可自动完成：

1. **文案生成** — 基于 DeepSeek 大模型生成营销文案、分镜脚本
2. **提示词优化** — 将文案转化为高质量图像/视频提示词
3. **文生图** — 调用 AI 模型生成配图
4. **图生视频** — 从图片生成短视频
5. **结果聚合** — 输出完整的内容包（文案 + 图片 + 视频 + 标签）

### 核心特性

- 🔗 **LangGraph 工作流编排** — 多智能体协同，模块化可扩展
- 📚 **RAG 知识增强** — 基于 Chroma 向量数据库，检索品牌风格和历史素材
- 🎨 **多模型支持** — HuggingFace / Replicate / OpenAI 灵活切换
- 🔌 **RESTful API** — FastAPI 提供完整接口，易于集成
- 🏃 **开箱即用** — 无 API Key 也可运行演示模式

## 项目结构

```
mediagen/
├── main.py                  # FastAPI 应用入口
├── requirements.txt         # 依赖清单
├── .env.example             # 环境变量模板
├── README.md                # 项目说明
│
├── app/                     # 应用核心代码
│   ├── config.py            # 配置管理
│   │
│   ├── api/                 # API 层
│   │   ├── routes.py        # FastAPI 路由
│   │   └── schemas.py       # Pydantic 数据模型
│   │
│   ├── core/                # 核心工作流
│   │   ├── workflow.py      # LangGraph 工作流编排
│   │   └── agents.py        # 多智能体定义
│   │
│   ├── models/              # AI 模型调用
│   │   ├── text_gen.py      # 文本生成（DeepSeek）
│   │   ├── image_gen.py     # 文生图
│   │   └── video_gen.py     # 图生视频
│   │
│   ├── rag/                 # RAG 检索增强
│   │   ├── vector_store.py  # Chroma 向量数据库
│   │   └── retriever.py     # 检索器
│   │
│   └── utils/
│       └── helpers.py       # 工具函数
│
├── examples/
│   ├── demo.py              # 交互式/命令行 Demo
│   └── demo_result.json     # 演示输出结果
│
├── tests/
│   └── test_api.py          # API 测试脚本
│
└── data/
    ├── vector_store/        # 向量数据库持久化
    └── output/              # 生成的文件输出
        ├── images/
        ├── videos/
        └── json/
```

## 快速开始

### 1. 环境要求

- Python 3.10+
- pip / conda

### 2. 安装依赖

```bash
# 克隆项目后
cd mediagen

# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

### 3. 配置 API Key（可选）

复制 `.env.example` 为 `.env`，填入你的 API Key：

```bash
cp .env.example .env
```

**无需配置也可运行** — 系统会自动使用模拟模式生成演示内容。

支持的 API Key：
| 服务 | 必要? | 说明 |
|------|-------|------|
| `DEEPSEEK_API_KEY` | 推荐 | 高质量文案生成 |
| `REPLICATE_API_KEY` | 可选 | 文生图/文生视频 |
| `OPENAI_API_KEY` | 可选 | DALL-E 文生图 |
| `HUGGINGFACE_API_KEY` | 可选 | 开源模型推理 |

### 4. 启动服务

```bash
python main.py
```

服务运行在 `http://localhost:8000`

- API 文档: `http://localhost:8000/docs`
- 健康检查: `http://localhost:8000/health`

### 5. 运行 Demo

```bash
# 命令行演示（预设主题）
python examples/demo.py

# 指定主题
python examples/demo.py --topic "智能家居新纪元"

# 交互模式
python examples/demo.py --interactive
```

### 6. 运行 API 测试

```bash
# 先确保服务已启动
python tests/test_api.py
```

## API 使用示例

### 一键生成内容

```bash
curl -X POST "http://localhost:8000/api/v1/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "AI 智能办公助手",
    "style": "科技感、专业",
    "target_audience": "职场人士",
    "generate_image": true,
    "generate_video": false
  }'
```

### 异步生成（后台任务）

```bash
# 提交任务
curl -X POST "http://localhost:8000/api/v1/generate/async" \
  -H "Content-Type: application/json" \
  -d '{"topic": "智能家居"}'

# 查询状态
curl "http://localhost:8000/api/v1/tasks/{task_id}"
```

### 导入知识库

```bash
curl -X POST "http://localhost:8000/api/v1/rag/ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "content": "品牌风格：简约科技风，蓝色主调...",
    "source_type": "brand_style"
  }'
```

### 搜索知识库

```bash
curl -X POST "http://localhost:8000/api/v1/rag/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "品牌风格", "top_k": 3}'
```

## 工作流架构

```
┌─────────────┐     ┌──────────────┐     ┌────────────────┐
│  主题输入    │ ──> │  文案生成     │ ──> │  提示词优化     │
│  (User/API)  │     │  (DeepSeek)  │     │  (Prompt Opt)  │
└─────────────┘     └──────────────┘     └───────┬────────┘
                                                  │
                    ┌─────────────────────────────┼──────────┐
                    │                             │          │
              ┌─────▼──────┐              ┌──────▼───────┐  │
              │  文生图     │              │  跳过图片    │  │
              │  (SD/FLUX) │              │              │  │
              └─────┬──────┘              └──────┬───────┘  │
                    │                            │          │
              ┌─────▼──────┐              ┌──────▼───────┐  │
              │  图生视频   │              │  跳过视频    │  │
              │  (SVD/etc) │              │              │  │
              └─────┬──────┘              └──────┬───────┘  │
                    │                            │          │
                    └────────────┬───────────────┘          │
                                 │                         │
                          ┌──────▼──────┐                  │
                          │  结果聚合   │ <────────────────┘
                          │  (格式化)   │
                          └──────┬──────┘
                                 │
                          ┌──────▼──────┐
                          │  最终输出    │
                          │ 文案+图+视频│
                          └─────────────┘
```

## 技术栈

| 组件 | 技术 |
|------|------|
| Web 框架 | FastAPI + Uvicorn |
| 工作流编排 | LangChain + LangGraph |
| 文本生成 | DeepSeek API |
| RAG 向量库 | Chroma + BGE Embeddings |
| 文生图 | SDXL / FLUX / DALL-E |
| 图生视频 | Stable Video Diffusion |
| 数据验证 | Pydantic v2 |

## 扩展指南

### 添加新的 AI 模型

1. 在 `app/models/` 下创建新模型模块
2. 实现 `generate()` 方法，返回文件路径列表
3. 在 `app/core/agents.py` 中创建对应的智能体节点
4. 在 `app/core/workflow.py` 中添加到工作流图

### 添加新的工作流节点

1. 在 `app/core/agents.py` 中定义新的 Agent 类（实现 `__call__(state) -> state`）
2. 在 `app/core/workflow.py` 中 `add_node()` 和 `add_edge()`

## License

MIT
