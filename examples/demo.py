"""
MediaForge 演示脚本
展示从主题输入到图文视频成品的完整 AI 创作管线
"""

import sys
import json
import logging
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.prompt import Prompt
from rich import print as rprint

from app.core.workflow import pipeline
from app.rag.retriever import retriever
from app.config import settings

console = Console()
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def print_banner():
    """打印启动横幅"""
    banner = """
╔══════════════════════════════════════════════════╗
║           MediaForge - AI 内容创作工坊            ║
║     从主题输入到图文视频成品的自动化管线           ║
╚══════════════════════════════════════════════════╝
    """
    console.print(banner, style="bold cyan")


def print_config_status():
    """打印配置状态"""
    table = Table(title="系统状态")
    table.add_column("模块", style="cyan")
    table.add_column("状态", style="green")

    deepseek_status = "✅ 已配置" if settings.deepseek_available else "⚠️ 使用模拟模式"
    table.add_row("DeepSeek API", deepseek_status)
    table.add_row("RAG 向量库", f"✅ {vector_store_count()} 条数据")
    table.add_row("文生图", f"🔧 {settings.IMAGE_MODEL_PROVIDER}")
    table.add_row("文生视频", f"🔧 {settings.VIDEO_MODEL_PROVIDER}")

    console.print(table)


def vector_store_count() -> int:
    """获取向量库文档数"""
    try:
        from app.rag.vector_store import vector_store
        return vector_store.count()
    except Exception:
        return 0


def print_result(result: dict):
    """打印生成结果"""
    if not result:
        console.print("\n[bold red]❌ 生成失败，未返回结果[/bold red]")
        return

    task_id = result.get("task_id", "N/A")
    text = result.get("text", {})
    image = result.get("image", {})
    video = result.get("video", {})

    # ---- 标题 ---- 
    title = text.get("title", "未命名")
    console.print(f"\n[bold green]━━━ 生成完成 ━━━[/bold green]")
    console.print(f"任务 ID: [dim]{task_id}[/dim]")
    console.print(f"\n[bold yellow]📄 标题: {title}[/bold yellow]")

    # ---- 文案 ----
    copywriting = text.get("copywriting", "")
    if copywriting:
        console.print("\n[bold]📝 文案内容:[/bold]")
        md = Markdown(copywriting[:800] + ("..." if len(copywriting) > 800 else ""))
        console.print(Panel(md, border_style="blue"))

    # ---- 分镜 ----
    storyboard = text.get("storyboard")
    if storyboard:
        console.print("\n[bold]🎬 分镜脚本:[/bold]")
        console.print(Panel(storyboard, border_style="magenta"))

    # ---- 标签 ----
    hashtags = text.get("hashtags", [])
    if hashtags:
        console.print(f"\n[bold]🏷️ 推荐标签:[/bold] {' '.join(hashtags)}")

    # ---- 输出文件 ----
    console.print("\n[bold]📁 输出文件:[/bold]")

    has_files = False

    if image and image.get("file_path"):
        console.print(f"  🖼️ 图片: [link=file:///{image['file_path']}]{image['file_path']}[/link]")
        has_files = True

    if video and video.get("file_path"):
        console.print(f"  🎥 视频: [link=file:///{video['file_path']}]{video['file_path']}[/link]")
        has_files = True

    if not has_files:
        console.print("  （未生成文件，配置 API Key 后生成真实内容）")

    # ---- RAG 上下文 ----
    rag_context = result.get("rag_context", [])
    if rag_context:
        console.print(f"\n[dim]📚 参考了 {len(rag_context)} 条知识库内容[/dim]")


def run_interactive():
    """交互式演示模式"""
    print_banner()
    print_config_status()

    # 导入示例数据
    try:
        retriever.ingest_sample_data()
        console.print("[dim]✅ 示例数据已导入知识库[/dim]")
    except Exception as e:
        console.print(f"[dim]导入示例数据: {e}[/dim]")

    while True:
        console.print("\n" + "─" * 50)
        topic = Prompt.ask("\n[bold cyan]🎯 请输入内容主题[/bold cyan] (输入 'exit' 退出)")

        if topic.lower() in ("exit", "quit", "q"):
            console.print("\n[bold]👋 感谢使用 MediaForge！[/bold]")
            break

        if not topic.strip():
            continue

        style = Prompt.ask("[bold cyan]🎨 风格指引[/bold cyan]", default="科技感")
        audience = Prompt.ask("[bold cyan]👥 目标受众[/bold cyan]", default="大众用户")
        gen_image = Prompt.ask("[bold cyan]🖼️ 生成图片?[/bold cyan]", default="y")
        gen_video = Prompt.ask("[bold cyan]🎬 生成视频?[/bold cyan]", default="n")

        console.print("\n[bold green]🚀 开始创作...[/bold green]")

        with console.status("[bold green]AI 创作进行中...", spinner="dots"):
            try:
                result = pipeline.run(
                    topic=topic,
                    style=style,
                    audience=audience,
                    generate_image=gen_image.lower() in ("y", "yes", "true"),
                    generate_video=gen_video.lower() in ("y", "yes", "true"),
                )
            except Exception as e:
                console.print(f"\n[bold red]❌ 生成失败: {e}[/bold red]")
                continue

        print_result(result)


def run_demo_topic(topic: str = None):
    """运行预设的演示主题"""
    if not topic:
        demo_topics = [
            "AI 智能办公助手",
            "智能家居新纪元",
            "绿色能源革命",
            "在线教育未来",
        ]
        topic = demo_topics[0]

    print_banner()
    print_config_status()

    console.print(f"\n[bold cyan]🎯 演示主题: {topic}[/bold cyan]")
    console.print("[dim]使用模拟模式（未配置 API Key）运行演示...[/dim]\n")

    # 导入示例数据
    try:
        retriever.ingest_sample_data()
    except Exception as e:
        pass

    with console.status("[bold green]🚀 AI 创作管线运行中...", spinner="dots"):
        try:
            result = pipeline.run(
                topic=topic,
                style="科技感、专业、现代",
                audience="科技爱好者与职场人士",
                generate_image=True,
                generate_video=False,
            )
        except Exception as e:
            console.print(f"\n[bold red]❌ 演示失败: {e}[/bold red]")
            return

    print_result(result)

    # 保存结果到 JSON
    output_path = Path("data/output/demo_result.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    console.print(f"\n[dim]📄 结果已保存到: {output_path}[/dim]")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MediaForge 演示工具")
    parser.add_argument("--topic", "-t", help="指定演示主题")
    parser.add_argument("--interactive", "-i", action="store_true", help="交互模式")
    args = parser.parse_args()

    if args.interactive:
        run_interactive()
    else:
        run_demo_topic(args.topic)
