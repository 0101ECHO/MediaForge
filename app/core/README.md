# MediaForge 核心工作流

基于 LangGraph 的多智能体工作流编排。

## 架构

工作流由 5 个节点组成，按顺序执行：

1. **文案生成智能体** (`CopywritingAgent`)
   - 接收主题，调用 DeepSeek 生成文案
   - 结合 RAG 检索的品牌风格参考

2. **提示词优化智能体** (`PromptOptimizerAgent`)
   - 将文案转化为图像/视频提示词
   - 输出中英文双语提示词

3. **文生图节点** (`ImageGenerationNode`)
   - 调用图像生成模型
   - 支持 HuggingFace / Replicate / OpenAI

4. **图生视频节点** (`VideoGenerationNode`)
   - 从生成的图片生成短视频
   - 支持 HuggingFace / Replicate

5. **结果聚合节点** (`ResultAggregator`)
   - 格式化所有输出
   - 构建最终结果

## 条件路由

- 根据 `generate_image` / `generate_video` 参数跳过对应节点
- 用 LangGraph 的条件边实现

## 扩展

在 `agents.py` 添加新的 Agent 类，在 `workflow.py` 注册节点和边即可。
