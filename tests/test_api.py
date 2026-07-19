"""
MediaForge API 测试脚本
使用 httpx 测试所有 API 端点
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

BASE_URL = "http://localhost:8000"


def test_health():
    """测试健康检查"""
    resp = httpx.get(f"{BASE_URL}/health")
    assert resp.status_code == 200
    data = resp.json()
    print(f"✅ 健康检查: {data}")
    return data


def test_generate():
    """测试内容生成"""
    payload = {
        "topic": "AI 智能办公助手",
        "style": "科技感、专业、现代",
        "target_audience": "科技爱好者",
        "extra_instructions": "突出效率提升",
        "generate_image": True,
        "generate_video": False,
    }
    resp = httpx.post(f"{BASE_URL}/api/v1/generate", json=payload, timeout=120)
    assert resp.status_code == 200
    data = resp.json()
    print(f"✅ 内容生成成功")
    print(f"   标题: {data.get('text', {}).get('title', 'N/A')}")
    print(f"   图片: {data.get('image', {}).get('file_path', '无')}")
    return data


def test_async_generate():
    """测试异步生成"""
    payload = {
        "topic": "智能家居新趋势",
        "generate_image": False,
        "generate_video": False,
    }
    resp = httpx.post(f"{BASE_URL}/api/v1/generate/async", json=payload, timeout=30)
    assert resp.status_code == 200
    task = resp.json()
    task_id = task["task_id"]
    print(f"✅ 异步任务已提交: {task_id}")

    # 轮询任务状态
    import time
    for _ in range(10):
        time.sleep(2)
        status_resp = httpx.get(f"{BASE_URL}/api/v1/tasks/{task_id}")
        assert status_resp.status_code == 200
        status = status_resp.json()
        print(f"   状态: {status['status']} ({status['progress']})")
        if status["status"] in ("completed", "failed"):
            break

    return status_resp.json()


def test_rag_ingest():
    """测试 RAG 知识库导入"""
    payload = {
        "content": "测试品牌风格：简约日式风格，使用大地色系，温暖自然的光影效果，文字简洁有诗意。",
        "metadata": {"brand": "测试品牌", "author": "测试"},
        "source_type": "brand_style",
    }
    resp = httpx.post(f"{BASE_URL}/api/v1/rag/ingest", json=payload, timeout=30)
    assert resp.status_code == 200
    data = resp.json()
    print(f"✅ RAG 导入成功: {data['count']} 条")
    return data


def test_rag_search():
    """测试 RAG 检索"""
    payload = {"query": "品牌风格", "top_k": 3}
    resp = httpx.post(f"{BASE_URL}/api/v1/rag/search", json=payload, timeout=30)
    assert resp.status_code == 200
    data = resp.json()
    print(f"✅ RAG 检索成功: {data['total']} 条结果")
    for r in data["results"]:
        print(f"   - {r['content'][:60]}...")
    return data


def test_copywriting_only():
    """测试仅生成文案"""
    payload = {
        "topic": "绿色能源革命",
        "style": "专业、环保",
        "target_audience": "环保人士",
    }
    resp = httpx.post(f"{BASE_URL}/api/v1/copywriting", json=payload, timeout=60)
    assert resp.status_code == 200
    data = resp.json()
    print(f"✅ 文案生成成功: {data['title']}")
    print(f"   文案长度: {len(data['copywriting'])} 字符")
    return data


def run_all_tests():
    """运行所有测试"""
    print("=" * 50)
    print("MediaForge API 测试套件")
    print("=" * 50)
    print(f"服务地址: {BASE_URL}")
    print()

    # 先检查服务是否运行
    try:
        test_health()
    except Exception as e:
        print(f"❌ 服务未运行: {e}")
        print("请先启动服务: python main.py")
        return

    tests = [
        ("RAG 导入", test_rag_ingest),
        ("RAG 检索", test_rag_search),
        ("仅生成文案", test_copywriting_only),
        ("完整内容生成", test_generate),
        ("异步生成", test_async_generate),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        print(f"\n--- {name} ---")
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"❌ 失败: {e}")
            failed += 1

    print("\n" + "=" * 50)
    print(f"测试结果: {passed} 通过, {failed} 失败")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()
