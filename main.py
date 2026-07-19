"""
MediaForge - AI 多媒体内容生成平台
入口文件：FastAPI 应用启动
"""

import uvicorn
from app.api.routes import app
from app.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app.api.routes:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,
        log_level=settings.LOG_LEVEL,
    )
