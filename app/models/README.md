# MediaForge AI 模型模块

封装各种 AI 模型的调用接口。

## 模块

### text_gen.py - 文本生成
- 基于 LangChain 的 DeepSeek 接入
- 文案生成（含 RAG 增强）
- 提示词优化（文生图/文生视频提示词）
- 无 API Key 时自动切换模拟模式

### image_gen.py - 文生图
- HuggingFace Inference API
- Replicate 平台
- OpenAI DALL-E
- 模拟模式（生成渐变色占位图）

### video_gen.py - 视频生成
- 文生视频（Text-to-Video）
- 图生视频（Image-to-Video）
- HuggingFace 和 Replicate 支持
- 模拟模式（生成占位描述文件）

## 配置

通过 `.env` 文件或环境变量配置：
- `IMAGE_MODEL_PROVIDER`: huggingface / replicate / openai
- `VIDEO_MODEL_PROVIDER`: huggingface / replicate
- 各平台的 API Key

## 添加新模型

继承现有模式，实现 `generate()` 方法返回文件路径列表。
