"""
MediaForge 工具函数
"""

import uuid
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Optional


def generate_task_id() -> str:
    """生成唯一任务 ID"""
    return f"task_{uuid.uuid4().hex[:12]}"


def generate_content_hash(content: str) -> str:
    """生成内容哈希用于去重"""
    return hashlib.md5(content.encode("utf-8")).hexdigest()


def ensure_output_dir(sub_dir: Optional[str] = None) -> Path:
    """确保输出目录存在并返回路径"""
    base = Path("./data/output")
    if sub_dir:
        target = base / sub_dir
    else:
        target = base / datetime.now().strftime("%Y%m%d")
    target.mkdir(parents=True, exist_ok=True)
    return target


def save_json_result(data: dict, filename: str) -> str:
    """保存 JSON 结果到输出目录"""
    out_dir = ensure_output_dir("json")
    filepath = out_dir / f"{filename}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return str(filepath)


def truncate_text(text: str, max_length: int = 100) -> str:
    """截断文本到指定长度"""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."
