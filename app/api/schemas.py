"""
MediaForge API 数据模型
定义请求和响应的 Pydantic 模型
"""

from pydantic import BaseModel, Field
from typing import Optional, Literal


# ========== 请求模型 ==========

class ContentRequest(BaseModel):
    """内容生成请求"""
    topic: str = Field(..., min_length=1, max_length=500, description="内容主题")
    style: Optional[str] = Field(None, description="风格指引（如：科技感、温馨、专业）")
    target_audience: Optional[str] = Field(None, description="目标受众")
    extra_instructions: Optional[str] = Field(None, description="额外要求")
    generate_image: bool = Field(True, description="是否生成图片")
    generate_video: bool = Field(True, description="是否生成视频")


class RAGIngestRequest(BaseModel):
    """RAG 知识库导入请求"""
    content: str = Field(..., description="要导入的文本内容")
    metadata: Optional[dict] = Field(default_factory=dict, description="附加元数据")
    source_type: Literal["brand_style", "reference_case", "asset"] = Field(
        "reference_case", description="内容类型"
    )


class RAGSearchRequest(BaseModel):
    """RAG 检索请求"""
    query: str = Field(..., description="检索查询")
    top_k: Optional[int] = Field(3, ge=1, le=20, description="返回结果数量")


# ========== 响应模型 ==========

class TextContent(BaseModel):
    """文案内容"""
    title: str = Field(..., description="内容标题")
    copywriting: str = Field(..., description="主文案正文")
    storyboard: Optional[str] = Field(None, description="分镜脚本")
    hashtags: list[str] = Field(default_factory=list, description="推荐标签")
    seo_keywords: list[str] = Field(default_factory=list, description="SEO关键词")


class GeneratedImage(BaseModel):
    """生成的图片"""
    file_path: str = Field(..., description="图片文件路径")
    prompt: str = Field(..., description="生成时使用的提示词")
    alt_text: str = Field("", description="图片替代文本")


class GeneratedVideo(BaseModel):
    """生成的视频"""
    file_path: str = Field(..., description="视频文件路径")
    duration_seconds: Optional[float] = Field(None, description="视频时长")
    prompt: str = Field(..., description="生成时使用的提示词")


class GenerationResult(BaseModel):
    """完整生成结果"""
    task_id: str = Field(..., description="任务唯一标识")
    text: TextContent = Field(..., description="文案内容")
    image: Optional[GeneratedImage] = Field(None, description="生成图片")
    video: Optional[GeneratedVideo] = Field(None, description="生成视频")
    rag_context: list[str] = Field(default_factory=list, description="RAG 检索的参考内容")


class TaskStatus(BaseModel):
    """任务状态"""
    task_id: str
    status: Literal["pending", "running", "completed", "failed"]
    progress: float = Field(0.0, ge=0.0, le=1.0)
    result: Optional[GenerationResult] = None
    error: Optional[str] = None
