# MediaForge RAG 检索增强模块

基于 Chroma 向量数据库的知识检索系统。

## 组件

### vector_store.py - 向量数据库
- 使用 ChromaDB 作为向量存储
- 嵌入模型: BAAI/bge-small-zh-v1.5（中英文双语）
- 支持文档分块、语义检索
- 自动持久化到磁盘

### retriever.py - 检索器
- 封装检索逻辑，格式化上下文
- `retrieve_context()`: 返回原始文本列表
- `format_context_prompt()`: 返回格式化后的提示词
- `ingest_sample_data()`: 导入示例品牌数据

## 数据来源

支持三种类型的内容：
- `brand_style`: 品牌风格指南
- `reference_case`: 参考案例
- `asset`: 历史素材

## 配置

- `VECTOR_STORE_PATH`: 向量库存储路径
- `CHUNK_SIZE`: 文本分块大小
- `CHUNK_OVERLAP`: 分块重叠
- `TOP_K_RETRIEVAL`: 检索返回数量
