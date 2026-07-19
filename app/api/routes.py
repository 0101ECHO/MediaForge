"""
MediaForge FastAPI 路由
提供 RESTful API 接口
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.api.schemas import (
    ContentRequest,
    RAGIngestRequest,
    RAGSearchRequest,
    GenerationResult,
    TextContent,
    GeneratedImage,
    GeneratedVideo,
    TaskStatus,
)
from app.core.workflow import pipeline
from app.models.text_gen import text_generator
from app.rag.vector_store import vector_store
from app.rag.retriever import retriever
from app.utils.helpers import generate_task_id, ensure_output_dir

logger = logging.getLogger(__name__)


# ========== 生命周期管理 ==========

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info("MediaForge 服务启动")
    # 导入示例数据到知识库
    try:
        retriever.ingest_sample_data()
    except Exception as e:
        logger.warning(f"导入示例数据失败（可忽略）: {e}")
    yield
    logger.info("MediaForge 服务关闭")


# ========== 应用实例 ==========

app = FastAPI(
    title="MediaForge - AI 多媒体内容生成平台",
    description="从主题输入到图文视频成品的自动化 AI 创作管线 API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========== 任务存储（内存） ==========

task_store: dict[str, TaskStatus] = {}


def _build_generation_result(state: dict) -> GenerationResult:
    """从工作流结果构建 GenerationResult"""
    text = state.get("text", {})
    image = state.get("image", {})
    video = state.get("video", {})
    rag_context = state.get("rag_context", [])

    text_content = TextContent(
        title=text.get("title", ""),
        copywriting=text.get("copywriting", ""),
        storyboard=text.get("storyboard"),
        hashtags=text.get("hashtags", []),
        seo_keywords=text.get("seo_keywords", []),
    )

    generated_image = None
    if image and image.get("file_path"):
        generated_image = GeneratedImage(
            file_path=image["file_path"],
            prompt=image.get("prompt", ""),
            alt_text=image.get("alt_text", ""),
        )

    generated_video = None
    if video and video.get("file_path"):
        generated_video = GeneratedVideo(
            file_path=video["file_path"],
            prompt=video.get("prompt", ""),
            duration_seconds=video.get("duration_seconds"),
        )

    return GenerationResult(
        task_id=state.get("task_id", ""),
        text=text_content,
        image=generated_image,
        video=generated_video,
        rag_context=rag_context,
    )


# ========== API 端点 ==========

@app.get("/")
async def root():
    """服务根路径"""
    return {
        "service": "MediaForge",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health")
async def health_check():
    """健康检查"""
    return {
        "status": "healthy",
        "deepseek_available": text_generator.llm is not None,
        "vector_store_docs": vector_store.count(),
    }


@app.post("/api/v1/generate", response_model=GenerationResult)
async def generate_content(request: ContentRequest):
    """
    一键生成完整的多媒体内容

    接收主题输入，执行完整的 AI 创作管线，返回文案、图片、视频。
    """
    task_id = generate_task_id()

    # 记录任务
    task_store[task_id] = TaskStatus(
        task_id=task_id,
        status="running",
        progress=0.0,
    )

    try:
        # 执行工作流
        result = pipeline.run(
            topic=request.topic,
            style=request.style,
            audience=request.target_audience,
            extra_instructions=request.extra_instructions,
            generate_image=request.generate_image,
            generate_video=request.generate_video,
            task_id=task_id,
        )

        generation_result = _build_generation_result(result)

        # 更新任务状态
        task_store[task_id] = TaskStatus(
            task_id=task_id,
            status="completed",
            progress=1.0,
            result=generation_result,
        )

        return generation_result

    except Exception as e:
        logger.error(f"内容生成失败: {e}")
        task_store[task_id] = TaskStatus(
            task_id=task_id,
            status="failed",
            progress=0.0,
            error=str(e),
        )
        raise HTTPException(status_code=500, detail=f"内容生成失败: {str(e)}")


@app.post("/api/v1/generate/async", response_model=TaskStatus)
async def generate_content_async(
    request: ContentRequest, background_tasks: BackgroundTasks
):
    """
    异步生成内容（后台任务）

    提交任务后立即返回 task_id，可通过 /api/v1/tasks/{task_id} 查询状态。
    """
    task_id = generate_task_id()

    task_store[task_id] = TaskStatus(
        task_id=task_id,
        status="pending",
        progress=0.0,
    )

    def run_task():
        try:
            task_store[task_id] = TaskStatus(
                task_id=task_id, status="running", progress=0.3
            )
            result = pipeline.run(
                topic=request.topic,
                style=request.style,
                audience=request.target_audience,
                extra_instructions=request.extra_instructions,
                generate_image=request.generate_image,
                generate_video=request.generate_video,
                task_id=task_id,
            )
            generation_result = _build_generation_result(result)
            task_store[task_id] = TaskStatus(
                task_id=task_id,
                status="completed",
                progress=1.0,
                result=generation_result,
            )
        except Exception as e:
            logger.error(f"异步任务失败: {e}")
            task_store[task_id] = TaskStatus(
                task_id=task_id,
                status="failed",
                progress=0.0,
                error=str(e),
            )

    background_tasks.add_task(run_task)

    return TaskStatus(task_id=task_id, status="pending", progress=0.0)


@app.get("/api/v1/tasks/{task_id}", response_model=TaskStatus)
async def get_task_status(task_id: str):
    """查询任务状态"""
    task = task_store.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    return task


@app.post("/api/v1/rag/ingest")
async def ingest_to_knowledge_base(request: RAGIngestRequest):
    """导入内容到 RAG 知识库"""
    try:
        ids = vector_store.add_documents(
            texts=[request.content],
            metadatas=[{**request.metadata, "source_type": request.source_type}],
            chunk=True,
        )
        return {"message": "导入成功", "document_ids": ids, "count": len(ids)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"导入失败: {str(e)}")


@app.post("/api/v1/rag/search")
async def search_knowledge_base(request: RAGSearchRequest):
    """搜索 RAG 知识库"""
    try:
        docs = vector_store.similarity_search(request.query, top_k=request.top_k)
        results = []
        for doc in docs:
            results.append({
                "content": doc.page_content[:500],
                "metadata": doc.metadata,
                "score": doc.metadata.get("score", None),
            })
        return {"query": request.query, "results": results, "total": len(results)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"检索失败: {str(e)}")


@app.post("/api/v1/copywriting")
async def generate_copywriting(request: ContentRequest):
    """仅生成文案（不生成图片视频）"""
    try:
        result = text_generator.generate_copywriting(
            topic=request.topic,
            style=request.style,
            audience=request.target_audience,
            extra_instructions=request.extra_instructions,
        )
        return {
            "title": result.get("title"),
            "copywriting": result.get("copywriting"),
            "storyboard": result.get("storyboard"),
            "hashtags": result.get("hashtags", []),
            "seo_keywords": result.get("seo_keywords", []),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文案生成失败: {str(e)}")


# ========== 静态文件服务 ==========

@app.get("/api/v1/files/{file_type:str}/{filename:str}")
async def get_generated_file(file_type: str, filename: str):
    """
    获取生成的文件（图片/视频）

    文件存储在 data/output/{file_type}/
    """
    from pathlib import Path

    file_path = Path(f"data/output/{file_type}/{filename}")
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="文件不存在")

    media_type_map = {
        "images": "image/png",
        "videos": "video/mp4",
    }
    media_type = media_type_map.get(file_type, "application/octet-stream")

    return FileResponse(str(file_path), media_type=media_type)


# ========== 工作流可视化 ==========

@app.get("/api/v1/workflow/graph")
async def get_workflow_graph():
    """获取工作流图"""
    try:
        from app.core.workflow import pipeline as wf_pipeline
        graph_data = wf_pipeline.get_workflow_graph()
        return JSONResponse(content={"graph": "Mermaid diagram available"})
    except Exception as e:
        logger.warning(f"工作流图生成失败: {e}")
        return {"note": "工作流图需要安装额外依赖", "error": str(e)}
