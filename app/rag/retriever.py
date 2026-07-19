"""
MediaForge 检索器模块
封装 RAG 检索逻辑，提供上下文构建功能
"""

import logging
from typing import Optional

from app.rag.vector_store import vector_store

logger = logging.getLogger(__name__)


class Retriever:
    """RAG 检索器，用于获取生成内容的参考上下文"""

    def __init__(self):
        self.store = vector_store

    def retrieve_context(self, query: str, top_k: int = 3) -> list[str]:
        """
        检索与查询相关的上下文内容

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            上下文文本列表
        """
        try:
            docs = self.store.similarity_search(query, top_k=top_k)
            contexts = []

            for doc in docs:
                source = doc.metadata.get("source_type", "未知来源")
                content = doc.page_content.strip()
                if content:
                    contexts.append(f"[来源: {source}] {content}")

            if not contexts:
                logger.info("未检索到相关上下文")
                return []

            logger.info(f"检索到 {len(contexts)} 条上下文信息")
            return contexts

        except Exception as e:
            logger.warning(f"RAG 检索出错: {e}")
            return []

    def format_context_prompt(self, query: str, top_k: int = 3) -> str:
        """
        将检索结果格式化为提示词上下文

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            格式化后的提示词上下文
        """
        contexts = self.retrieve_context(query, top_k=top_k)
        if not contexts:
            return ""

        prompt = "\n\n## 参考上下文（来自品牌知识库）：\n"
        for i, ctx in enumerate(contexts, 1):
            prompt += f"\n{i}. {ctx}\n"
        prompt += "\n请参考以上风格和素材进行创作。"
        return prompt

    def ingest_sample_data(self):
        """导入示例品牌数据，用于演示"""
        sample_data = [
            {
                "text": """品牌风格指南 - 科技极简风
                视觉风格：简洁、现代、高质感，使用大量留白和几何图形。
                色彩体系：主色调深空蓝(#0A1628)，辅以渐变蓝紫色。
                字体：标题使用无衬线粗体，正文为细体。
                语气：专业、自信、有温度，避免过度夸张的营销用语。
                图片风格：高清产品图、抽象的科技元素、人物工作场景。
                视频风格：节奏明快，转场流畅，配乐现代电子。""",
                "metadata": {"source_type": "brand_style", "title": "品牌视觉指南"},
            },
            {
                "text": """品牌文案规范 - 科技产品线
                标题要求：简洁有力，不超过15字，突出核心卖点。
                副标题：补充说明价值主张，不超过30字。
                正文结构：问题引入 -> 解决方案 -> 价值证明 -> 行动号召。
                关键词库：创新、高效、智能、安全、稳定、专业、未来。
                禁止用语：夸大承诺（"最好""第一"）、复杂术语、负面比较。""",
                "metadata": {"source_type": "brand_style", "title": "品牌文案规范"},
            },
            {
                "text": """参考案例 - 智能办公产品推广
                核心信息：AI赋能办公，提升3倍效率。
                视觉：以"人+AI协作"为视觉主线，蓝色为主调。
                文案要点：从"繁忙的日常"到"AI解放创造力"的叙事弧线。
                发布策略：短视频平台（15-30秒）+ 图文平台（长文）。""",
                "metadata": {"source_type": "reference_case", "title": "智能办公推广案例"},
            },
        ]

        texts = [item["text"] for item in sample_data]
        metadatas = [item["metadata"] for item in sample_data]
        ids = self.store.add_documents(texts, metadatas, chunk=False)
        logger.info(f"已导入 {len(ids)} 条示例数据到知识库")
        return ids


# 全局单例
retriever = Retriever()
