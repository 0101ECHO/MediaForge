"""
MediaForge 文生图模块
支持 HuggingFace 本地模型 / Replicate API / OpenAI DALL-E
同时提供模拟模式用于演示
"""

import io
import json
import logging
import uuid
from pathlib import Path
from typing import Optional

import httpx
from PIL import Image as PILImage

from app.config import settings
from app.utils.helpers import ensure_output_dir

logger = logging.getLogger(__name__)

# 文生图模型配置映射
IMAGE_MODEL_CONFIGS = {
    "huggingface": {
        "default_model": "stabilityai/stable-diffusion-xl-base-1.0",
        "api_url_template": "https://api-inference.huggingface.co/models/{model_name}",
    },
    "replicate": {
        "default_model": "black-forest-labs/flux-schnell",
        "api_url": "https://api.replicate.com/v1/predictions",
    },
    "openai": {
        "default_model": "dall-e-3",
        "api_url": "https://api.openai.com/v1/images/generations",
    },
    "siliconflow": {
        "default_model": "black-forest-labs/FLUX.1-schnell",
        "api_url": "https://api.siliconflow.cn/v1/image/generations",
    },
}


class ImageGenerator:
    """图像生成器"""

    def __init__(self):
        self.provider = settings.IMAGE_MODEL_PROVIDER
        self.model_name = settings.IMAGE_MODEL_NAME

    def generate(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        width: int = 1024,
        height: int = 1024,
        num_images: int = 1,
    ) -> list[str]:
        """
        生成图片

        Args:
            prompt: 提示词
            negative_prompt: 负面提示词
            width: 图片宽度
            height: 图片高度
            num_images: 生成数量

        Returns:
            生成图片的文件路径列表
        """
        if self.provider == "siliconflow":
            return self._generate_siliconflow(prompt, negative_prompt, num_images)
        elif self.provider == "huggingface":
            return self._generate_huggingface(prompt, negative_prompt, num_images)
        elif self.provider == "replicate":
            return self._generate_replicate(prompt, negative_prompt, num_images)
        elif self.provider == "openai":
            return self._generate_openai(prompt, num_images)
        else:
            logger.warning(f"不支持的图片生成提供商: {self.provider}，使用模拟模式")
            return self._generate_mock(prompt, num_images)

    def _generate_siliconflow(
        self, prompt: str, negative_prompt: Optional[str] = None, num_images: int = 1
    ) -> list[str]:
        """通过硅基流动 API 生成图片（OpenAI 兼容接口）"""
        try:
            if not settings.SILICONFLOW_API_KEY:
                logger.info("硅基流动 API Key 未配置，使用模拟模式")
                return self._generate_mock(prompt, num_images)

            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "n": num_images,
                "size": "1024x1024",
            }
            if negative_prompt:
                payload["negative_prompt"] = negative_prompt

            headers = {
                "Authorization": f"Bearer {settings.SILICONFLOW_API_KEY}",
                "Content-Type": "application/json",
            }

            api_url = IMAGE_MODEL_CONFIGS["siliconflow"]["api_url"]
            logger.info(f"调用硅基流动: {self.model_name}")

            response = httpx.post(api_url, headers=headers, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()

            output_dir = ensure_output_dir("images")
            paths = []

            for i, img_entry in enumerate(data.get("data", [])):
                img_url = img_entry.get("url")
                img_b64 = img_entry.get("b64_json")
                if img_url:
                    img_resp = httpx.get(img_url, timeout=60)
                    img_resp.raise_for_status()
                    content = img_resp.content
                elif img_b64:
                    import base64
                    content = base64.b64decode(img_b64)
                else:
                    continue

                filename = f"{uuid.uuid4().hex[:8]}_sf_{i}.png"
                filepath = output_dir / filename
                with open(filepath, "wb") as f:
                    f.write(content)
                paths.append(str(filepath))

            logger.info(f"硅基流动生成了 {len(paths)} 张图片")
            return paths if paths else self._generate_mock(prompt, num_images)

        except Exception as e:
            logger.error(f"硅基流动图片生成失败: {e}")
            return self._generate_mock(prompt, num_images)

    def _generate_huggingface(
        self, prompt: str, negative_prompt: Optional[str] = None, num_images: int = 1
    ) -> list[str]:
        """通过 HuggingFace Inference API 生成图片"""
        try:
            config = IMAGE_MODEL_CONFIGS["huggingface"]
            api_url = config["api_url_template"].format(model_name=self.model_name)
            hf_key = getattr(settings, "HUGGINGFACE_API_KEY", "")

            payload = {
                "inputs": prompt,
                "parameters": {
                    "negative_prompt": negative_prompt or "",
                    "num_images_per_prompt": num_images,
                },
            }

            # 检查是否有 API Key - 如果没有则 fallback 到模拟
            if not hf_key:
                logger.info("HuggingFace API Key 未配置，使用模拟模式")
                return self._generate_mock(prompt, num_images)

            headers = {"Authorization": f"Bearer {hf_key}"}

            response = httpx.post(api_url, headers=headers, json=payload, timeout=120)
            response.raise_for_status()

            output_dir = ensure_output_dir("images")
            paths = []

            if response.headers.get("content-type", "").startswith("image"):
                # 单张图片
                filename = f"{uuid.uuid4().hex[:8]}_image.png"
                filepath = output_dir / filename
                with open(filepath, "wb") as f:
                    f.write(response.content)
                paths.append(str(filepath))
            else:
                # 多张图片
                results = response.json()
                for i, result in enumerate(results):
                    img_data = result.get("image_bytes") or result.get("generated_image")
                    if img_data:
                        filename = f"{uuid.uuid4().hex[:8]}_img_{i}.png"
                        filepath = output_dir / filename
                        with open(filepath, "wb") as f:
                            f.write(img_data.encode() if isinstance(img_data, str) else img_data)
                        paths.append(str(filepath))

            logger.info(f"HuggingFace 生成了 {len(paths)} 张图片")
            return paths

        except Exception as e:
            logger.error(f"HuggingFace 图片生成失败: {e}")
            return self._generate_mock(prompt, num_images)

    def _generate_replicate(
        self, prompt: str, negative_prompt: Optional[str] = None, num_images: int = 1
    ) -> list[str]:
        """通过 Replicate API 生成图片（使用官方 SDK）"""
        try:
            if not settings.REPLICATE_API_KEY:
                logger.info("Replicate API Key 未配置，使用模拟模式")
                return self._generate_mock(prompt, num_images)

            import replicate
            import os

            os.environ["REPLICATE_API_TOKEN"] = settings.REPLICATE_API_KEY

            input_params = {
                "prompt": prompt,
                "num_outputs": num_images,
            }
            if negative_prompt:
                input_params["negative_prompt"] = negative_prompt

            logger.info(f"调用 Replicate: {self.model_name}")
            output = replicate.run(self.model_name, input=input_params)

            # replicate.run returns a list of URL strings
            if output is None:
                return self._generate_mock(prompt, num_images)

            output_dir = ensure_output_dir("images")
            paths = []

            urls = output if isinstance(output, list) else [output]
            for i, img_url in enumerate(urls):
                if isinstance(img_url, str) and img_url.startswith("http"):
                    img_resp = httpx.get(str(img_url), timeout=60)
                    img_resp.raise_for_status()
                    filename = f"{uuid.uuid4().hex[:8]}_replicate_{i}.png"
                    filepath = output_dir / filename
                    with open(filepath, "wb") as f:
                        f.write(img_resp.content)
                    paths.append(str(filepath))

            logger.info(f"Replicate 生成了 {len(paths)} 张图片")
            return paths if paths else self._generate_mock(prompt, num_images)

        except Exception as e:
            logger.error(f"Replicate 图片生成失败: {e}")
            return self._generate_mock(prompt, num_images)

    def _generate_openai(self, prompt: str, num_images: int = 1) -> list[str]:
        """通过 OpenAI DALL-E API 生成图片"""
        try:
            if not settings.OPENAI_API_KEY:
                logger.info("OpenAI API Key 未配置，使用模拟模式")
                return self._generate_mock(prompt, num_images)

            config = IMAGE_MODEL_CONFIGS["openai"]
            headers = {
                "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
                "Content-Type": "application/json",
            }

            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "n": num_images,
                "size": "1024x1024",
            }

            response = httpx.post(config["api_url"], headers=headers, json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()

            output_dir = ensure_output_dir("images")
            paths = []

            for i, img_data in enumerate(data.get("data", [])):
                img_url = img_data.get("url")
                if img_url:
                    img_resp = httpx.get(img_url, timeout=60)
                    filename = f"{uuid.uuid4().hex[:8]}_dalle_{i}.png"
                    filepath = output_dir / filename
                    with open(filepath, "wb") as f:
                        f.write(img_resp.content)
                    paths.append(str(filepath))

            logger.info(f"OpenAI 生成了 {len(paths)} 张图片")
            return paths

        except Exception as e:
            logger.error(f"OpenAI 图片生成失败: {e}")
            return self._generate_mock(prompt, num_images)

    def _generate_mock(self, prompt: str, num_images: int = 1) -> list[str]:
        """
        模拟图片生成（演示用）
        生成纯色占位图并嵌入提示词信息
        """
        output_dir = ensure_output_dir("images")
        paths = []

        for i in range(num_images):
            filename = f"{uuid.uuid4().hex[:8]}_mock_img_{i}.png"
            filepath = output_dir / filename

            # 生成一张渐变色的占位图
            img = PILImage.new("RGB", (1024, 1024), color=(10, 22, 40))
            from PIL import ImageDraw, ImageFont

            draw = ImageDraw.Draw(img)
            # 绘制渐变矩形
            for y in range(1024):
                r = int(10 + (y / 1024) * 60)
                g = int(22 + (y / 1024) * 80)
                b = int(40 + (y / 1024) * 120)
                draw.line([(0, y), (1024, y)], fill=(r, g, b))

            # 添加文字
            draw.text((50, 400), f"[模拟图片 - {self.model_name}]", fill=(255, 255, 255))
            draw.text((50, 450), f"提示词: {prompt[:50]}...", fill=(200, 200, 200))
            draw.text((50, 500), "（配置 API Key 后可生成真实图片）", fill=(150, 150, 150))

            img.save(filepath, "PNG")
            paths.append(str(filepath))

        logger.info(f"模拟生成了 {len(paths)} 张占位图片")
        return paths


# 全局单例
image_generator = ImageGenerator()
