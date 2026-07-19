"""
MediaForge 文本生成模块
基于 DeepSeek API 实现文案生成和提示词优化
"""

import json
import logging
from typing import Optional

from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

from app.config import settings
from app.rag.retriever import retriever

logger = logging.getLogger(__name__)

# ---------- Prompt 模板 ----------

COPYWRITING_SYSTEM_PROMPT = """你是一个专业的 AI 多媒体内容创作专家，擅长品牌营销文案、视频分镜脚本和社媒内容创作。

你的工作流程：
1. 分析用户提供的主题和要求
2. 参考品牌风格和参考案例（如果有提供）
3. 生成完整的內容方案

输出格式要求（JSON）：
{{
    "title": "内容标题（简洁有力）",
    "copywriting": "主文案正文（完整、结构清晰）",
    "storyboard": "分镜脚本（如适用，描述画面、文字、时长）",
    "hashtags": ["推荐标签1", "推荐标签2", "推荐标签3", "推荐标签4", "推荐标签5"],
    "seo_keywords": ["关键词1", "关键词2", "关键词3"]
}}
请确保输出是合法的 JSON 格式。"""

COPYWRITING_USER_PROMPT_TEMPLATE = """请为以下主题创作完整的多媒体内容方案：

## 主题
{topic}

## 目标受众
{audience}

## 风格要求
{style}

## 额外要求
{extra}

{rag_context}

请生成完整的文案、分镜、标签等内容。"""

PROMPT_OPTIMIZER_SYSTEM_PROMPT = """你是一个 AI 提示词优化专家。你的任务是将用户提供的原始创作需求转化为高质量、结构化的提示词，供图像生成 AI 和视频生成 AI 使用。

优化原则：
1. 清晰具体：使用视觉化的描述语言
2. 风格明确：指定艺术风格、配色、光影
3. 结构完整：包含主体、背景、构图、情绪
4. 中英文双语：提供中文和英文版本

输出格式（JSON）：
{{
    "image_prompt_zh": "中文图像提示词",
    "image_prompt_en": "English image prompt",
    "video_prompt_zh": "中文视频提示词（包含动态描述）",
    "video_prompt_en": "English video prompt",
    "negative_prompt": "负面提示词（要避免的内容）",
    "style_tags": ["风格1", "风格2"],
    "parameters": {{
        "aspect_ratio": "16:9",
        "mood": "氛围描述"
    }}
}}
请确保输出合法的 JSON。"""

PROMPT_OPTIMIZER_USER_TEMPLATE = """请根据以下内容创作需求，优化生成图像和视频的提示词：

## 主题
{topic}

## 文案摘要
{copy_excerpt}

## 风格要求
{style}

## 目标受众
{audience}

请输出结构化的中英文提示词。"""

TITLE_TAGS_SYSTEM_PROMPT = """你是一个社媒发布策略专家。根据给定内容，生成最优的发布标题、标签组合和发布建议。

输出格式（JSON）：
{{
    "publish_title": "发布标题（吸引点击）",
    "alternative_titles": ["备选标题1", "备选标题2"],
    "hashtags": ["#标签1", "#标签2", "#标签3", "#标签4", "#标签5"],
    "best_platform": "推荐发布平台",
    "publish_time_suggestion": "推荐发布时间"
}}"""


class TextGenerator:
    """文本生成器 - 基于 DeepSeek"""

    def __init__(self):
        self._llm: Optional[ChatDeepSeek] = None

    @property
    def llm(self) -> ChatDeepSeek:
        """获取 DeepSeek LLM 实例（延迟加载）"""
        if self._llm is None:
            if not settings.deepseek_available:
                logger.warning("DeepSeek API 未配置，将使用模拟模式")
                self._llm = None
            else:
                self._llm = ChatDeepSeek(
                    model=settings.DEEPSEEK_MODEL,
                    api_key=settings.DEEPSEEK_API_KEY,
                    base_url=settings.DEEPSEEK_API_BASE,
                    temperature=0.7,
                    max_tokens=4096,
                )
        return self._llm

    def generate_copywriting(
        self,
        topic: str,
        style: Optional[str] = None,
        audience: Optional[str] = None,
        extra_instructions: Optional[str] = None,
        use_rag: bool = True,
    ) -> dict:
        """
        生成完整的文案内容

        Args:
            topic: 内容主题
            style: 风格指引
            audience: 目标受众
            extra_instructions: 额外要求
            use_rag: 是否使用 RAG 增强

        Returns:
            包含 title, copywriting, storyboard, hashtags, seo_keywords 的字典
        """
        # 获取 RAG 上下文
        rag_context = ""
        if use_rag:
            rag_context = retriever.format_context_prompt(topic)
            logger.info("已获取 RAG 上下文")

        # 构建用户提示
        user_prompt = COPYWRITING_USER_PROMPT_TEMPLATE.format(
            topic=topic,
            audience=audience or "大众用户",
            style=style or "默认风格",
            extra=extra_instructions or "无",
            rag_context=rag_context,
        )

        if not self.llm:
            return self._mock_copywriting(topic, style, audience)

        try:
            messages = [
                SystemMessage(content=COPYWRITING_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
            response = self.llm.invoke(messages)
            result = self._parse_json_response(response.content)
            return result
        except Exception as e:
            logger.error(f"文案生成失败: {e}")
            return self._mock_copywriting(topic, style, audience)

    def optimize_prompt(
        self,
        topic: str,
        copy_excerpt: str,
        style: Optional[str] = None,
        audience: Optional[str] = None,
    ) -> dict:
        """
        优化生成提示词（用于文生图和图生视频）

        Args:
            topic: 原始主题
            copy_excerpt: 文案摘要
            style: 风格要求
            audience: 目标受众

        Returns:
            包含 image_prompt, video_prompt 等字段的字典
        """
        user_prompt = PROMPT_OPTIMIZER_USER_TEMPLATE.format(
            topic=topic,
            copy_excerpt=copy_excerpt[:500],
            style=style or "默认",
            audience=audience or "大众",
        )

        if not self.llm:
            return self._mock_prompts(topic, style)

        try:
            messages = [
                SystemMessage(content=PROMPT_OPTIMIZER_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
            response = self.llm.invoke(messages)
            result = self._parse_json_response(response.content)
            return result
        except Exception as e:
            logger.error(f"提示词优化失败: {e}")
            return self._mock_prompts(topic, style)

    def _parse_json_response(self, content: str) -> dict:
        """安全解析 LLM 返回的 JSON"""
        # 尝试提取 JSON 代码块
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            logger.warning("JSON 解析失败，尝试修复...")
            # 尝试补齐可能缺失的引号等
            try:
                # 找到第一个 { 和最后一个 }
                start = content.index("{")
                end = content.rindex("}") + 1
                return json.loads(content[start:end])
            except (ValueError, json.JSONDecodeError):
                logger.error("无法解析 LLM 输出为 JSON")
                return {"title": "生成失败", "copywriting": content[:500]}

    # ========== 模拟模式（无 API Key 时使用） ==========

    def _mock_copywriting(self, topic: str, style: str = None, audience: str = None) -> dict:
        """模拟文案生成（演示用）"""
        return {
            "title": f"探索{topic}的未来可能性",
            "copywriting": (
                f"# {topic}：开启智能新时代\n\n"
                f"在这个快速变化的时代，{topic}正在重新定义我们的工作和生活方式。\n\n"
                f"## 为什么是现在？\n"
                f"技术已经成熟，市场正在爆发。根据最新研究，{topic}领域的年增长率超过35%，"
                f"预计在未来三年内将影响超过10亿用户。\n\n"
                f"## 核心优势\n"
                f"1. **效率提升**：自动化处理重复性工作，释放创造力\n"
                f"2. **智能决策**：数据驱动的洞察，帮助做出更明智的选择\n"
                f"3. **体验升级**：个性化服务，让每个用户感受专属关怀\n\n"
                f"## 立即行动\n"
                f"不要错过这波浪潮。现在就加入{topic}的创新之旅，"
                f"与我们一起塑造未来。\n\n"
                f"---\n"
                f"*科技赋能，未来已来*"
            ),
            "storyboard": (
                "【开场 3秒】黑屏渐亮，打字机效果打出主题关键词\n"
                "【3-8秒】科技感场景，数据流和几何图形动态展示\n"
                "【8-15秒】产品/解决方案场景展示，用户使用特写\n"
                "【15-20秒】数据图表动画，展示增长和影响\n"
                "【20-25秒】用户评价或成功案例展示\n"
                "【25-30秒】品牌 Logo + Slogan + 行动号召"
            ),
            "hashtags": [f"#{topic}", "#科技创新", "#智能未来", "#效率提升", "#数字化转型"],
            "seo_keywords": [topic, "人工智能", "智能化", "数字化转型", "科技创新"],
        }

    def _mock_prompts(self, topic: str, style: str = None) -> dict:
        """模拟提示词生成（演示用）"""
        return {
            "image_prompt_zh": (
                f"一张关于{topic}的科技感概念图，"
                f"蓝色和紫色渐变色调，数字数据流和几何图形漂浮在深色背景中，"
                f"中心有一个发光的主体，整体氛围现代、专业、富有未来感，"
                f"高品质，8K细节，柔和的体积光"
            ),
            "image_prompt_en": (
                f"A futuristic concept image about {topic}, "
                f"blue and purple gradient color palette, digital data streams "
                f"and geometric shapes floating in dark background, "
                f"a glowing central subject, modern and professional atmosphere, "
                f"high quality, 8K detail, volumetric lighting"
            ),
            "video_prompt_zh": (
                f"关于{topic}的动态视频，镜头从远到近推进，"
                f"数据流和光效在画面中流动，科技感粒子特效，"
                f"色彩从深蓝渐变到亮蓝，节奏明快，转场流畅"
            ),
            "video_prompt_en": (
                f"Dynamic video about {topic}, camera zooming in, "
                f"data streams and light effects flowing through the scene, "
                f"tech particle effects, color gradient from dark blue to bright blue, "
                f"fast-paced, smooth transitions"
            ),
            "negative_prompt": "模糊，低质量，失真，文字，水印，混乱构图",
            "style_tags": ["科技感", "现代", "专业"],
            "parameters": {
                "aspect_ratio": "16:9",
                "mood": "现代、科技、充满希望",
            },
        }


# 全局单例
text_generator = TextGenerator()
