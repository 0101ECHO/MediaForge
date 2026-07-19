"""
MediaForge 视频生成模块
支持文生视频和图生视频
提供 Seedance 2.0 / Replicate / HuggingFace 接口和模拟模式
"""

import base64
import json
import logging
import time
import uuid
from pathlib import Path
from typing import Optional

import httpx

from app.config import settings
from app.utils.helpers import ensure_output_dir

logger = logging.getLogger(__name__)

# 视频模型配置映射
VIDEO_MODEL_CONFIGS = {
    "huggingface": {
        "default_text_to_video": "damo-vilab/text-to-video-ms-1.7b",
        "default_img_to_video": "stabilityai/stable-video-diffusion-img2vid-xt",
        "api_url_template": "https://api-inference.huggingface.co/models/{model_name}",
    },
    "replicate": {
        "default_text_to_video": "stability-ai/stable-video-diffusion",
        "default_img_to_video": "stability-ai/stable-video-diffusion",
        "api_url": "https://api.replicate.com/v1/predictions",
    },
    "seedance": {
        "default_text_to_video": "seedance-2.0",
        "default_img_to_video": "seedance-2.0",
        "api_url": "https://ark.cn-beijing.volces.com/api/v3",
    },
    "siliconflow": {
        "default_text_to_video": "Wan-AI/Wan2.2-T2V-A14B",
        "default_img_to_video": "Wan-AI/Wan2.2-I2V-A14B",
        "api_url": "https://api.siliconflow.cn/v1",
    },
}


class VideoGenerator:
    """视频生成器"""

    def __init__(self):
        self.provider = settings.VIDEO_MODEL_PROVIDER
        self.text_to_video_model = settings.VIDEO_MODEL_NAME
        self.img_to_video_model = settings.IMAGE_TO_VIDEO_MODEL_NAME

    def text_to_video(self, prompt: str, duration: int = 5) -> list[str]:
        """文生视频"""
        logger.info(f"文生视频: prompt='{prompt[:50]}...', duration={duration}s")

        if self.provider == "siliconflow":
            return self._text_to_video_siliconflow(prompt, duration)
        elif self.provider == "seedance":
            return self._text_to_video_seedance(prompt, duration)
        elif self.provider == "huggingface":
            return self._text_to_video_huggingface(prompt)
        elif self.provider == "replicate":
            return self._text_to_video_replicate(prompt)
        else:
            logger.warning(f"不支持的视频生成提供商: {self.provider}，使用模拟模式")
            return self._generate_mock_video(prompt, mode="text_to_video")

    def image_to_video(
        self,
        image_path: str,
        prompt: Optional[str] = None,
        duration: int = 4,
    ) -> list[str]:
        """图生视频"""
        logger.info(f"图生视频: image='{image_path}', duration={duration}s")

        if self.provider == "siliconflow":
            return self._image_to_video_siliconflow(image_path, prompt, duration)
        elif self.provider == "seedance":
            return self._image_to_video_seedance(image_path, prompt, duration)
        elif self.provider == "huggingface":
            return self._image_to_video_huggingface(image_path, prompt)
        elif self.provider == "replicate":
            return self._image_to_video_replicate(image_path, prompt)
        else:
            return self._generate_mock_video(
                prompt or "image_to_video", mode="image_to_video"
            )

    # ====== 硅基流动（图生视频 / 文生视频） ======

    def _text_to_video_siliconflow(self, prompt: str, duration: int = 5) -> list[str]:
        """通过硅基流动 API 文生视频"""
        try:
            if not settings.SILICONFLOW_API_KEY:
                logger.info("硅基流动 API Key 未配置，使用模拟模式")
                return self._generate_mock_video(prompt, mode="text_to_video")

            config = VIDEO_MODEL_CONFIGS["siliconflow"]
            headers = {
                "Authorization": f"Bearer {settings.SILICONFLOW_API_KEY}",
                "Content-Type": "application/json",
            }

            payload = {
                "model": self.text_to_video_model,
                "prompt": prompt,
                "image_size": "1280x720",
            }

            return self._siliconflow_video_poll(config, headers, payload, prompt, "t2v")

        except Exception as e:
            logger.error(f"硅基流动文生视频失败: {e}")
            return self._generate_mock_video(prompt, mode="text_to_video")

    def _image_to_video_siliconflow(
        self, image_path: str, prompt: Optional[str] = None, duration: int = 5
    ) -> list[str]:
        """通过硅基流动 API 图生视频"""
        try:
            if not settings.SILICONFLOW_API_KEY:
                logger.info("硅基流动 API Key 未配置，使用模拟模式")
                return self._generate_mock_video(
                    prompt or "image_to_video", mode="image_to_video"
                )

            config = VIDEO_MODEL_CONFIGS["siliconflow"]
            headers = {
                "Authorization": f"Bearer {settings.SILICONFLOW_API_KEY}",
                "Content-Type": "application/json",
            }

            with open(image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()

            payload = {
                "model": self.img_to_video_model,
                "prompt": prompt or "",
                "image_size": "1280x720",
                "image": f"data:image/png;base64,{img_b64}",
            }

            return self._siliconflow_video_poll(config, headers, payload, prompt or "i2v", "i2v")

        except Exception as e:
            logger.error(f"硅基流动图生视频失败: {e}")
            return self._generate_mock_video(
                prompt or "image_to_video", mode="image_to_video"
            )

    def _siliconflow_video_poll(
        self, config: dict, headers: dict, payload: dict, prompt: str, mode: str
    ) -> list[str]:
        """硅基流动异步视频：提交 + 轮询"""
        # 提交 POST /v1/video/submit
        submit_url = f"{config['api_url']}/video/submit"
        response = httpx.post(submit_url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        task = response.json()

        request_id = task.get("requestId")
        if not request_id:
            logger.error(f"硅基流动任务提交失败: {task}")
            return self._generate_mock_video(prompt, mode=mode)

        logger.info(f"硅基流动视频任务已提交: {request_id}")

        # 轮询 POST /v1/video/status
        status_url = f"{config['api_url']}/video/status"
        for _ in range(120):
            time.sleep(3)
            status_resp = httpx.post(
                status_url, headers=headers, json={"requestId": request_id}, timeout=30
            )
            status_resp.raise_for_status()
            status_data = status_resp.json()

            status = status_data.get("status")
            if status == "Succeed":
                output_dir = ensure_output_dir("videos")
                paths = []

                videos = status_data.get("results", {}).get("videos", [])
                for i, video in enumerate(videos):
                    video_url = video.get("url") if isinstance(video, dict) else video
                    if isinstance(video_url, str) and video_url.startswith("http"):
                        video_resp = httpx.get(str(video_url), timeout=120)
                        video_resp.raise_for_status()
                        filename = f"{uuid.uuid4().hex[:8]}_sf_{mode}_{i}.mp4"
                        filepath = output_dir / filename
                        with open(filepath, "wb") as f:
                            f.write(video_resp.content)
                        paths.append(str(filepath))

                logger.info(f"硅基流动视频成功: {paths}")
                return paths if paths else self._generate_mock_video(prompt, mode=mode)

            elif status == "Failed":
                logger.error(f"硅基流动视频失败: {status_data.get('reason')}")
                return self._generate_mock_video(prompt, mode=mode)

        logger.warning("硅基流动视频生成超时")
        return self._generate_mock_video(prompt, mode=mode)

    # ====== Seedance 2.0（字节跳动火山引擎）======

    def _text_to_video_seedance(self, prompt: str, duration: int = 5) -> list[str]:
        """通过 Seedance API 文生视频"""
        try:
            if not settings.SEEDANCE_API_KEY:
                logger.info("Seedance API Key 未配置，使用模拟模式")
                return self._generate_mock_video(prompt, mode="text_to_video")

            config = VIDEO_MODEL_CONFIGS["seedance"]
            headers = {
                "Authorization": f"Bearer {settings.SEEDANCE_API_KEY}",
                "Content-Type": "application/json",
            }

            payload = {
                "model": "seedance-2.0-t2v",
                "input": {
                    "prompt": prompt,
                    "duration": duration,
                },
            }

            return self._seedance_poll(config, headers, payload, prompt, "t2v")

        except Exception as e:
            logger.error(f"Seedance 文生视频失败: {e}")
            return self._generate_mock_video(prompt, mode="text_to_video")

    def _image_to_video_seedance(
        self, image_path: str, prompt: Optional[str] = None, duration: int = 5
    ) -> list[str]:
        """通过 Seedance API 图生视频"""
        try:
            if not settings.SEEDANCE_API_KEY:
                logger.info("Seedance API Key 未配置，使用模拟模式")
                return self._generate_mock_video(
                    prompt or "image_to_video", mode="image_to_video"
                )

            config = VIDEO_MODEL_CONFIGS["seedance"]
            headers = {
                "Authorization": f"Bearer {settings.SEEDANCE_API_KEY}",
                "Content-Type": "application/json",
            }

            # 读取图片并 base64 编码
            with open(image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()

            payload = {
                "model": "seedance-2.0-i2v",
                "input": {
                    "image": f"data:image/png;base64,{img_b64}",
                    "duration": duration,
                },
            }
            if prompt:
                payload["input"]["prompt"] = prompt

            return self._seedance_poll(
                config, headers, payload, prompt or "i2v", "i2v"
            )

        except Exception as e:
            logger.error(f"Seedance 图生视频失败: {e}")
            return self._generate_mock_video(
                prompt or "image_to_video", mode="image_to_video"
            )

    def _seedance_poll(
        self, config: dict, headers: dict, payload: dict, prompt: str, mode: str
    ) -> list[str]:
        """Seedance 异步任务提交 + 轮询"""
        # 提交任务
        submit_url = f"{config['api_url']}/video/generations"
        response = httpx.post(submit_url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        task = response.json()

        task_id = task.get("id") or task.get("task_id")
        if not task_id:
            logger.error(f"Seedance 任务提交失败，未返回 task_id: {task}")
            return self._generate_mock_video(prompt, mode=mode)

        logger.info(f"Seedance 任务已提交: {task_id}")

        # 轮询结果
        for attempt in range(120):
            time.sleep(3)
            status_resp = httpx.get(
                f"{submit_url}/{task_id}", headers=headers, timeout=30
            )
            status_resp.raise_for_status()
            status_data = status_resp.json()

            status = status_data.get("status") or status_data.get("task_status")
            if status in ("succeeded", "completed", "SUCCEEDED"):
                output_dir = ensure_output_dir("videos")
                paths = []

                results = status_data.get("output", {}).get("results", [])
                video_urls = status_data.get("output", {}).get("video_urls", [])
                all_urls = results or video_urls or [status_data.get("output")]

                for i, item in enumerate(all_urls):
                    video_url = item.get("url") if isinstance(item, dict) else item
                    if isinstance(video_url, str) and video_url.startswith("http"):
                        video_resp = httpx.get(str(video_url), timeout=120)
                        video_resp.raise_for_status()
                        filename = f"{uuid.uuid4().hex[:8]}_seedance_{mode}_{i}.mp4"
                        filepath = output_dir / filename
                        with open(filepath, "wb") as f:
                            f.write(video_resp.content)
                        paths.append(str(filepath))

                logger.info(f"Seedance 视频生成成功: {paths}")
                return paths if paths else self._generate_mock_video(prompt, mode=mode)

            elif status in ("failed", "FAILED"):
                logger.error(
                    f"Seedance 生成失败: {status_data.get('error')}"
                )
                return self._generate_mock_video(prompt, mode=mode)

        logger.warning("Seedance 生成超时")
        return self._generate_mock_video(prompt, mode=mode)

    # ====== HuggingFace ======

    def _text_to_video_huggingface(self, prompt: str) -> list[str]:
        """通过 HuggingFace 文生视频"""
        try:
            config = VIDEO_MODEL_CONFIGS["huggingface"]
            api_url = config["api_url_template"].format(
                model_name=self.text_to_video_model
            )
            hf_key = getattr(settings, "HUGGINGFACE_API_KEY", None)
            if not hf_key:
                logger.info("HuggingFace API Key 未配置，使用模拟模式")
                return self._generate_mock_video(prompt, mode="text_to_video")

            headers = {"Authorization": f"Bearer {hf_key}"}
            response = httpx.post(
                api_url, headers=headers, json={"inputs": prompt}, timeout=300
            )
            response.raise_for_status()

            output_dir = ensure_output_dir("videos")
            filename = f"{uuid.uuid4().hex[:8]}_t2v.mp4"
            filepath = output_dir / filename
            with open(filepath, "wb") as f:
                f.write(response.content)

            logger.info(f"HuggingFace 文生视频成功: {filepath}")
            return [str(filepath)]

        except Exception as e:
            logger.error(f"HuggingFace 文生视频失败: {e}")
            return self._generate_mock_video(prompt, mode="text_to_video")

    def _image_to_video_huggingface(
        self, image_path: str, prompt: Optional[str] = None
    ) -> list[str]:
        """通过 HuggingFace 图生视频"""
        try:
            config = VIDEO_MODEL_CONFIGS["huggingface"]
            api_url = config["api_url_template"].format(
                model_name=self.img_to_video_model
            )
            hf_key = getattr(settings, "HUGGINGFACE_API_KEY", None)
            if not hf_key:
                logger.info("HuggingFace API Key 未配置，使用模拟模式")
                return self._generate_mock_video(
                    prompt or "image_to_video", mode="image_to_video"
                )

            with open(image_path, "rb") as f:
                img_data = f.read()

            headers = {"Authorization": f"Bearer {hf_key}"}
            files = {"inputs": img_data}
            if prompt:
                files["parameters"] = (None, json.dumps({"prompt": prompt}))

            response = httpx.post(api_url, headers=headers, files=files, timeout=300)
            response.raise_for_status()

            output_dir = ensure_output_dir("videos")
            filename = f"{uuid.uuid4().hex[:8]}_i2v.mp4"
            filepath = output_dir / filename
            with open(filepath, "wb") as f:
                f.write(response.content)

            logger.info(f"HuggingFace 图生视频成功: {filepath}")
            return [str(filepath)]

        except Exception as e:
            logger.error(f"HuggingFace 图生视频失败: {e}")
            return self._generate_mock_video(
                prompt or "image_to_video", mode="image_to_video"
            )

    # ====== Replicate ======

    def _text_to_video_replicate(self, prompt: str) -> list[str]:
        """通过 Replicate SDK 文生视频"""
        try:
            if not settings.REPLICATE_API_KEY:
                logger.info("Replicate API Key 未配置，使用模拟模式")
                return self._generate_mock_video(prompt, mode="text_to_video")

            import replicate
            import os

            os.environ["REPLICATE_API_TOKEN"] = settings.REPLICATE_API_KEY

            logger.info(f"调用 Replicate 文生视频: {self.text_to_video_model}")
            output = replicate.run(
                self.text_to_video_model, input={"prompt": prompt}
            )

            if output is None:
                return self._generate_mock_video(prompt, mode="text_to_video")

            output_dir = ensure_output_dir("videos")
            paths = []
            urls = output if isinstance(output, list) else [output]
            for i, video_url in enumerate(urls):
                if isinstance(video_url, str) and video_url.startswith("http"):
                    video_resp = httpx.get(str(video_url), timeout=120)
                    video_resp.raise_for_status()
                    filename = f"{uuid.uuid4().hex[:8]}_t2v_{i}.mp4"
                    filepath = output_dir / filename
                    with open(filepath, "wb") as f:
                        f.write(video_resp.content)
                    paths.append(str(filepath))

            logger.info(f"Replicate 文生视频成功: {paths}")
            return paths if paths else self._generate_mock_video(prompt, mode="text_to_video")

        except Exception as e:
            logger.error(f"Replicate 文生视频失败: {e}")
            return self._generate_mock_video(prompt, mode="text_to_video")

    def _image_to_video_replicate(
        self, image_path: str, prompt: Optional[str] = None
    ) -> list[str]:
        """通过 Replicate SDK 图生视频"""
        try:
            if not settings.REPLICATE_API_KEY:
                logger.info("Replicate API Key 未配置，使用模拟模式")
                return self._generate_mock_video(
                    prompt or "image_to_video", mode="image_to_video"
                )

            import replicate
            import os

            os.environ["REPLICATE_API_TOKEN"] = settings.REPLICATE_API_KEY

            input_params = {"input_image": open(image_path, "rb")}
            if prompt:
                input_params["prompt"] = prompt

            logger.info(f"调用 Replicate 图生视频: {self.img_to_video_model}")
            output = replicate.run(self.img_to_video_model, input=input_params)

            if output is None:
                return self._generate_mock_video(
                    prompt or "image_to_video", mode="image_to_video"
                )

            output_dir = ensure_output_dir("videos")
            paths = []
            urls = output if isinstance(output, list) else [output]
            for i, video_url in enumerate(urls):
                if isinstance(video_url, str) and video_url.startswith("http"):
                    video_resp = httpx.get(str(video_url), timeout=120)
                    video_resp.raise_for_status()
                    filename = f"{uuid.uuid4().hex[:8]}_i2v_{i}.mp4"
                    filepath = output_dir / filename
                    with open(filepath, "wb") as f:
                        f.write(video_resp.content)
                    paths.append(str(filepath))

            logger.info(f"Replicate 图生视频成功: {paths}")
            return (
                paths
                if paths
                else self._generate_mock_video(
                    prompt or "image_to_video", mode="image_to_video"
                )
            )

        except Exception as e:
            logger.error(f"Replicate 图生视频失败: {e}")
            return self._generate_mock_video(
                prompt or "image_to_video", mode="image_to_video"
            )

    # ====== 模拟模式 ======

    def _generate_mock_video(self, prompt: str, mode: str = "text_to_video") -> list[str]:
        """模拟视频生成（演示用）"""
        output_dir = ensure_output_dir("videos")
        filename = f"{uuid.uuid4().hex[:8]}_{'t2v' if mode == 'text_to_video' else 'i2v'}.mp4"
        filepath = output_dir / filename.replace(".mp4", "_placeholder.txt")

        info = {
            "mode": mode,
            "prompt": prompt,
            "note": "这是占位文件。配置 API Key 后可生成真实视频。",
            "expected_duration_seconds": 5 if mode == "text_to_video" else 4,
            "provider": self.provider,
            "model": self.text_to_video_model if mode == "text_to_video" else self.img_to_video_model,
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

        logger.info(f"模拟视频占位文件: {filepath}")
        return [str(filepath)]


# 全局单例
video_generator = VideoGenerator()
