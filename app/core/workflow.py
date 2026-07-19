"""
MediaForge LangGraph 多智能体工作流编排
定义从主题输入到图文视频成品的完整管线
"""

import logging
from typing import TypedDict, Annotated, Optional

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.core.agents import (
    CopywritingAgent,
    PromptOptimizerAgent,
    ImageGenerationNode,
    VideoGenerationNode,
    ResultAggregator,
)
from app.utils.helpers import generate_task_id

logger = logging.getLogger(__name__)


# ========== 工作流状态定义 ==========

class WorkflowState(TypedDict):
    """工作流状态的类型定义"""
    # 输入
    task_id: str
    topic: str
    style: Optional[str]
    audience: Optional[str]
    extra_instructions: Optional[str]
    generate_image: bool
    generate_video: bool

    # 中间结果
    rag_context: list[str]
    text_content: Optional[dict]
    optimized_prompts: Optional[dict]
    generated_images: Optional[dict]
    generated_videos: Optional[dict]

    # 最终结果
    summary: Optional[dict]
    final_result: Optional[dict]


# ========== 条件路由函数 ==========

def should_generate_image(state: WorkflowState) -> str:
    """判断是否需要生成图片"""
    if state.get("generate_image", True):
        return "image_generation"
    return "skip_image"


def should_generate_video(state: WorkflowState) -> str:
    """判断是否需要生成视频"""
    if state.get("generate_video", True):
        return "video_generation"
    return "skip_video"


# ========== 构建工作流图 ==========

def build_workflow() -> StateGraph:
    """
    构建 LangGraph 多智能体工作流

    工作流节点：
    1. copywriting_agent - 文案生成智能体
    2. prompt_optimizer - 提示词优化智能体
    3. image_generation - 文生图节点
    4. video_generation - 图生视频节点
    5. result_aggregator - 结果聚合节点

    流程：
    主题输入 -> 文案生成 -> 提示词优化 -> [文生图 -> 图生视频] -> 结果聚合 -> 输出
    """
    # 创建状态图
    workflow = StateGraph(WorkflowState)

    # 注册节点
    workflow.add_node("copywriting_agent", CopywritingAgent())
    workflow.add_node("prompt_optimizer", PromptOptimizerAgent())
    workflow.add_node("image_generation", ImageGenerationNode())
    workflow.add_node("video_generation", VideoGenerationNode())
    workflow.add_node("result_aggregator", ResultAggregator())

    # 添加条件跳过节点（空操作节点）
    def skip_image(state: WorkflowState) -> WorkflowState:
        logger.info("跳过图片生成（根据用户设置）")
        return state

    def skip_video(state: WorkflowState) -> WorkflowState:
        logger.info("跳过视频生成（根据用户设置）")
        return state

    workflow.add_node("skip_image", skip_image)
    workflow.add_node("skip_video", skip_video)

    # 设置入口
    workflow.set_entry_point("copywriting_agent")

    # 定义边
    # 文案 -> 提示词优化
    workflow.add_edge("copywriting_agent", "prompt_optimizer")

    # 提示词 -> 条件判断是否文生图
    workflow.add_conditional_edges(
        "prompt_optimizer",
        should_generate_image,
        {
            "image_generation": "image_generation",
            "skip_image": "skip_image",
        },
    )

    # 文生图 -> 条件判断是否图生视频
    workflow.add_conditional_edges(
        "image_generation",
        should_generate_video,
        {
            "video_generation": "video_generation",
            "skip_video": "skip_video",
        },
    )

    # 跳过图片 -> 如果跳过图片仍需要判断是否生成视频
    workflow.add_conditional_edges(
        "skip_image",
        should_generate_video,
        {
            "video_generation": "video_generation",
            "skip_video": "skip_video",
        },
    )

    # 视频生成 / 跳过视频 -> 结果聚合
    workflow.add_edge("video_generation", "result_aggregator")
    workflow.add_edge("skip_video", "result_aggregator")

    # 结果聚合 -> 结束
    workflow.add_edge("result_aggregator", END)

    return workflow


# ========== 工作流执行器 ==========

class MediaForgePipeline:
    """多媒体内容生成管线"""

    def __init__(self):
        self.graph = build_workflow()
        self.memory = MemorySaver()
        self.app = self.graph.compile(checkpointer=self.memory)

    def run(
        self,
        topic: str,
        style: Optional[str] = None,
        audience: Optional[str] = None,
        extra_instructions: Optional[str] = None,
        generate_image: bool = True,
        generate_video: bool = True,
        task_id: Optional[str] = None,
    ) -> dict:
        """
        执行完整的多媒体内容生成管线

        Args:
            topic: 内容主题
            style: 风格指引
            audience: 目标受众
            extra_instructions: 额外要求
            generate_image: 是否生成图片
            generate_video: 是否生成视频
            task_id: 任务 ID（自动生成如果未提供）

        Returns:
            最终的 generation result
        """
        tid = task_id or generate_task_id()

        initial_state: WorkflowState = {
            "task_id": tid,
            "topic": topic,
            "style": style,
            "audience": audience,
            "extra_instructions": extra_instructions,
            "generate_image": generate_image,
            "generate_video": generate_video,
            # 中间状态初始化
            "rag_context": [],
            "text_content": None,
            "optimized_prompts": None,
            "generated_images": None,
            "generated_videos": None,
            # 最终结果
            "summary": None,
            "final_result": None,
        }

        logger.info(f"===== MediaForge 管线启动 =====")
        logger.info(f"任务 ID: {tid}")
        logger.info(f"主题: {topic}")
        logger.info(f"生成图片: {generate_image}, 生成视频: {generate_video}")

        # 执行工作流
        config = {"configurable": {"thread_id": tid}}
        result = self.app.invoke(initial_state, config=config)

        logger.info(f"===== MediaForge 管线完成 =====")

        return result.get("final_result", result.get("summary", result))

    def get_workflow_graph(self) -> bytes:
        """
        获取工作流图（Mermaid / PNG）

        Returns:
            图的二进制数据
        """
        return self.app.get_graph().draw_mermaid_png()


# 全局单例
pipeline = MediaForgePipeline()
