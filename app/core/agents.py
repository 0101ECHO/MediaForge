"""
MediaForge 多智能体定义
每个智能体负责工作流中的一个环节
"""

import logging
from typing import Any

from app.models.text_gen import text_generator, retriever

logger = logging.getLogger(__name__)


class CopywritingAgent:
    """文案生成智能体"""

    def __call__(self, state: dict) -> dict:
        """
        根据主题生成文案

        Args:
            state: 工作流状态
                - topic: 主题
                - style: 风格
                - audience: 目标受众
                - extra_instructions: 额外要求

        Returns:
            更新后的状态（添加 text_content）
        """
        topic = state.get("topic", "")
        style = state.get("style")
        audience = state.get("audience")
        extra = state.get("extra_instructions")

        logger.info(f"[文案智能体] 开始为 '{topic}' 生成文案")

        # 获取 RAG 上下文
        rag_context = retriever.retrieve_context(topic)

        result = text_generator.generate_copywriting(
            topic=topic,
            style=style,
            audience=audience,
            extra_instructions=extra,
            use_rag=True,
        )

        logger.info(f"[文案智能体] 文案生成完成，标题: {result.get('title', 'N/A')}")

        return {
            **state,
            "text_content": result,
            "rag_context": rag_context,
        }


class PromptOptimizerAgent:
    """提示词优化智能体"""

    def __call__(self, state: dict) -> dict:
        """
        优化生成图像和视频提示词

        Args:
            state: 工作流状态（需包含 text_content）

        Returns:
            更新后的状态（添加 optimized_prompts）
        """
        topic = state.get("topic", "")
        text_content = state.get("text_content", {})
        style = state.get("style")
        audience = state.get("audience")

        # 取文案摘要用于提示词优化
        copywriting = text_content.get("copywriting", "")
        copy_excerpt = copywriting[:300] if copywriting else topic

        logger.info(f"[提示词智能体] 开始优化 '{topic}' 的提示词")

        prompts = text_generator.optimize_prompt(
            topic=topic,
            copy_excerpt=copy_excerpt,
            style=style,
            audience=audience,
        )

        logger.info(f"[提示词智能体] 提示词优化完成")

        return {
            **state,
            "optimized_prompts": prompts,
        }


class ImageGenerationNode:
    """文生图调用节点"""

    def __init__(self):
        from app.models.image_gen import image_generator

        self.generator = image_generator

    def __call__(self, state: dict) -> dict:
        """
        根据优化后的提示词生成图片

        Args:
            state: 工作流状态（需包含 optimized_prompts）

        Returns:
            更新后的状态（添加 generated_images）
        """
        prompts = state.get("optimized_prompts", {})
        image_prompt = prompts.get(
            "image_prompt_en",
            prompts.get("image_prompt_zh", state.get("topic", "")),
        )

        logger.info(f"[文生图节点] 开始生成图片")

        image_paths = self.generator.generate(
            prompt=image_prompt,
            negative_prompt=prompts.get("negative_prompt"),
        )

        result = {
            "file_paths": image_paths,
            "prompt_used": image_prompt,
        }

        logger.info(f"[文生图节点] 生成了 {len(image_paths)} 张图片")

        return {
            **state,
            "generated_images": result,
        }


class VideoGenerationNode:
    """图生视频调用节点"""

    def __init__(self):
        from app.models.video_gen import video_generator

        self.generator = video_generator

    def __call__(self, state: dict) -> dict:
        """
        从生成的图片生成视频

        Args:
            state: 工作流状态（需包含 generated_images 和 optimized_prompts）

        Returns:
            更新后的状态（添加 generated_videos）
        """
        images = state.get("generated_images", {})
        prompts = state.get("optimized_prompts", {})
        image_paths = images.get("file_paths", [])

        video_prompt = prompts.get(
            "video_prompt_en",
            prompts.get("video_prompt_zh", state.get("topic", "")),
        )

        logger.info(f"[图生视频节点] 开始生成视频")

        all_video_paths = []

        if image_paths:
            # 从第一张图片生成视频
            video_paths = self.generator.image_to_video(
                image_path=image_paths[0],
                prompt=video_prompt,
            )
            all_video_paths.extend(video_paths)
        else:
            # 没有图片，使用文生视频
            video_paths = self.generator.text_to_video(prompt=video_prompt)
            all_video_paths.extend(video_paths)

        result = {
            "file_paths": all_video_paths,
            "prompt_used": video_prompt,
        }

        logger.info(f"[图生视频节点] 生成了 {len(all_video_paths)} 个视频")

        return {
            **state,
            "generated_videos": result,
        }


class ResultAggregator:
    """结果聚合与格式化节点"""

    def __call__(self, state: dict) -> dict:
        """
        聚合所有智能体的输出并格式化

        Args:
            state: 完整工作流状态

        Returns:
            格式化后的最终结果
        """
        text_content = state.get("text_content") or {}
        generated_images = state.get("generated_images") or {}
        generated_videos = state.get("generated_videos") or {}

        logger.info(f"[聚合节点] 开始聚合所有结果")

        # 构建输出摘要
        summary = {
            "task_id": state.get("task_id", "unknown"),
            "topic": state.get("topic", ""),
            "title": text_content.get("title", ""),
            "hashtags": text_content.get("hashtags", []),
            "outputs": {
                "copywriting": {
                    "length": len(text_content.get("copywriting", "")),
                    "has_storyboard": bool(text_content.get("storyboard")),
                    "seo_keywords": text_content.get("seo_keywords", []),
                },
                "images": {
                    "count": len(generated_images.get("file_paths", [])),
                    "files": generated_images.get("file_paths", []),
                },
                "videos": {
                    "count": len(generated_videos.get("file_paths", [])),
                    "files": generated_videos.get("file_paths", []),
                },
            },
            "rag_context_count": len(state.get("rag_context", [])),
        }

        logger.info(f"[聚合节点] 聚合完成")

        return {
            **state,
            "summary": summary,
            "final_result": {
                "task_id": state.get("task_id", "unknown"),
                "text": text_content,
                "image": {
                    "file_path": generated_images.get("file_paths", [None])[0],
                    "prompt": generated_images.get("prompt_used", ""),
                    "alt_text": text_content.get("title", ""),
                },
                "video": {
                    "file_path": generated_videos.get("file_paths", [None])[0],
                    "prompt": generated_videos.get("prompt_used", ""),
                },
                "rag_context": state.get("rag_context", []),
            },
        }
