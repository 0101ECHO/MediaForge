# MediaForge API 层

提供 RESTful API 接口，基于 FastAPI 构建。

## API 文档

启动服务后访问 `http://localhost:8000/docs` 查看交互式 API 文档。

## 端点概览

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 服务信息 |
| GET | `/health` | 健康检查 |
| POST | `/api/v1/generate` | 一键生成内容（同步） |
| POST | `/api/v1/generate/async` | 异步生成内容 |
| GET | `/api/v1/tasks/{task_id}` | 查询任务状态 |
| POST | `/api/v1/copywriting` | 仅生成文案 |
| POST | `/api/v1/rag/ingest` | 导入知识库 |
| POST | `/api/v1/rag/search` | 搜索知识库 |
| GET | `/api/v1/files/{type}/{filename}` | 获取生成的文件 |

## 数据模型

定义在 `schemas.py`，使用 Pydantic v2。

## 任务管理

同步任务直接返回结果；异步任务先返回 task_id，通过轮询获取完成状态。
