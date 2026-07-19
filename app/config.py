"""
MediaForge 配置管理
使用 pydantic-settings 从 .env 和系统环境变量加载配置
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal


class Settings(BaseSettings):
    """应用全局配置"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- DeepSeek API ----
    DEEPSEEK_API_KEY: str = ""
    DEEPSEEK_API_BASE: str = "https://api.deepseek.com/v1"
    DEEPSEEK_MODEL: str = "deepseek-chat"

    # ---- 向量数据库 ----
    VECTOR_STORE_PATH: str = "./data/vector_store"

    # ---- 文生图模型 ----
    # 可选: siliconflow / replicate / huggingface / openai
    IMAGE_MODEL_PROVIDER: Literal[
        "siliconflow", "replicate", "huggingface", "openai"
    ] = "siliconflow"
    IMAGE_MODEL_NAME: str = "black-forest-labs/FLUX.1-schnell"

    # 硅基流动 API（国内直连）
    SILICONFLOW_API_KEY: str = ""
    SILICONFLOW_API_BASE: str = "https://api.siliconflow.cn/v1"
    # 备用模型
    IMAGE_STYLE_REF_MODEL: str = "black-forest-labs/FLUX.1-dev"

    # Replicate API（海外）
    REPLICATE_API_KEY: str = ""
    # OpenAI API（海外备选）
    OPENAI_API_KEY: str = ""

    # ---- 视频生成模型 ----
    # 可选: siliconflow / seedance / replicate / huggingface
    VIDEO_MODEL_PROVIDER: Literal[
        "siliconflow", "seedance", "replicate", "huggingface"
    ] = "siliconflow"
    VIDEO_MODEL_NAME: str = "Wan-AI/Wan2.2-T2V-A14B"
    # 图生视频模型（硅基流动的 I2V 模型）
    IMAGE_TO_VIDEO_MODEL_NAME: str = "Wan-AI/Wan2.2-I2V-A14B"

    # Seedance API（国内备选）
    SEEDANCE_API_KEY: str = ""
    SEEDANCE_API_BASE: str = "https://ark.cn-beijing.volces.com/api/v3"

    # ---- 服务配置 ----
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    LOG_LEVEL: str = "info"

    # ---- RAG 配置 ----
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K_RETRIEVAL: int = 3

    @property
    def deepseek_available(self) -> bool:
        return bool(self.DEEPSEEK_API_KEY)

    @property
    def image_gen_available(self) -> bool:
        return bool(self.SILICONFLOW_API_KEY) or bool(self.REPLICATE_API_KEY) or bool(self.OPENAI_API_KEY)

    @property
    def video_gen_available(self) -> bool:
        return bool(self.SEEDANCE_API_KEY) or bool(self.REPLICATE_API_KEY)


settings = Settings()
