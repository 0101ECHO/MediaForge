"""
MediaForge 向量数据库模块
基于 Chroma 实现，使用内置轻量嵌入模型（ONNX 驱动，无需 PyTorch）
"""

import logging
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """向量数据库管理器"""

    def __init__(self, persist_directory: Optional[str] = None):
        self.persist_directory = persist_directory or settings.VECTOR_STORE_PATH
        self._chroma_client: Optional[chromadb.Client] = None
        self._collection: Optional[Chroma] = None

    @property
    def chroma_client(self) -> chromadb.Client:
        """获取 Chroma 客户端"""
        if self._chroma_client is None:
            persist_path = Path(self.persist_directory)
            persist_path.mkdir(parents=True, exist_ok=True)

            self._chroma_client = chromadb.PersistentClient(
                path=str(persist_path),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        return self._chroma_client

    @property
    def collection(self) -> Chroma:
        """获取 Chroma 集合（使用默认的 ONNX 嵌入）"""
        if self._collection is None:
            # 使用 Chroma 默认的 all-MiniLM-L6-v2 ONNX 嵌入（轻量，无需 PyTorch）
            self._collection = Chroma(
                client=self.chroma_client,
                collection_name="mediaforge_knowledge",
            )
            logger.info("向量库已初始化（使用 Chroma 默认嵌入模型）")
        return self._collection

    def add_documents(
        self,
        texts: list[str],
        metadatas: Optional[list[dict]] = None,
        chunk: bool = True,
    ) -> list[str]:
        """
        添加文档到向量库

        Args:
            texts: 文本列表
            metadatas: 可选的元数据列表
            chunk: 是否自动分块

        Returns:
            文档 ID 列表
        """
        if not texts:
            return []

        if chunk:
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
                separators=["\n\n", "\n", "。", "；", "，", " ", ""],
            )
            all_chunks = []
            all_metadatas = []

            for i, text in enumerate(texts):
                chunks = splitter.split_text(text)
                all_chunks.extend(chunks)
                meta = metadatas[i] if metadatas and i < len(metadatas) else {}
                all_metadatas.extend(
                    [{**meta, "chunk_index": j} for j in range(len(chunks))]
                )

            texts = all_chunks
            metadatas = all_metadatas

        docs = [
            Document(page_content=t, metadata=m or {})
            for t, m in zip(texts, metadatas or [{}] * len(texts))
        ]

        ids = self.collection.add_documents(docs)
        logger.info(f"已添加 {len(ids)} 个文档片段到向量库")
        return ids

    def similarity_search(self, query: str, top_k: int = None) -> list[Document]:
        """
        语义相似度检索

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            相关文档列表
        """
        k = top_k or settings.TOP_K_RETRIEVAL
        results = self.collection.similarity_search(query, k=k)
        logger.info(f"检索到 {len(results)} 个相关文档")
        return results

    def delete_collection(self):
        """删除整个集合"""
        try:
            self.chroma_client.delete_collection("mediaforge_knowledge")
            self._collection = None
            logger.info("向量库集合已删除")
        except Exception as e:
            logger.error(f"删除向量库失败: {e}")

    def count(self) -> int:
        """获取文档数量"""
        try:
            return self.chroma_client.get_collection("mediaforge_knowledge").count()
        except Exception:
            return 0


# 全局单例
vector_store = VectorStoreManager()
