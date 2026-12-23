"""PGVector 版父块检索器：pgvector 粗召回 → 百炼 rerank 精排 → 回表取父块。

与 app/modules/rag/retriever.py（Milvus 版）并存，不修改原文件。
使用方式：把 notebook 里的
    from app.modules.rag.retriever import ParentChunkRetriever
换成
    from app.modules.rag.retriever_pg import ParentChunkRetriever
"""

import asyncio

from langchain_core.documents import Document
from langchain_postgres import PGVector

from app.core.logging import get_logger
from app.infra.database import AsyncSessionFactory
from app.modules.rag.models import ParentChunk
from app.modules.rag.repository import ParentChunkRepository
from app.modules.rag.reranker import DashScopeReranker, create_reranker

logger = get_logger(__name__)


class ParentChunkRetriever:
    """基于 PGVector 的父块检索器。"""

    def __init__(
        self,
        vector_store: PGVector,
        reranker: DashScopeReranker | None = None,
        recall_k: int = 20,
    ) -> None:
        self.vector_store = vector_store
        self.reranker = reranker or create_reranker()
        self.recall_k = recall_k
        logger.info("PGVector ParentChunkRetriever 初始化完成✅️")

    async def _search_candidates(
        self,
        query: str,
        k: int,
        product_id: int,
    ) -> list[Document]:
        """粗召回子块。

        PGVector 的 async 接口要求创建时带 async_mode=True（否则报 _async_engine not found）。
        而 notebook 里是按默认同步模式创建的，所以这里按实例模式自动选择调用方式：
        同步实例丢线程池执行，异步实例直接 await。
        """
        if getattr(self.vector_store, "async_mode", False):
            return await self.vector_store.asimilarity_search(
                query=query,
                k=k,
                filter={"product_id": product_id},
            )
        return await asyncio.to_thread(
            self.vector_store.similarity_search,
            query=query,
            k=k,
            filter={"product_id": product_id},
        )

    async def retrieve(self, query: str, k: int, product_id: int) -> list[ParentChunk]:
        # 1.在指定产品内粗召回子块（多拿一些给 rerank 精排用）
        candidates = await self._search_candidates(
            query=query,
            k=max(self.recall_k, k),
            product_id=product_id,
        )
        if not candidates:
            logger.info(f"产品 {product_id} 未召回任何子块：query={query!r}")
            return []

        # 2.百炼 rerank 精排，保留前 k 条子块
        child_chunks = await self.reranker.arerank_documents(
            query,
            candidates,
            top_n=k,
        )

        # 3.提取 parent_id，并按照精排后的召回顺序去重（保持顺序）
        parent_ids = list(
            dict.fromkeys(  # 用 dict.fromkeys 对 parent_id 滤重
                child.metadata["parent_id"]
                for child in child_chunks
                if child.metadata.get("parent_id")
            )
        )
        if not parent_ids:
            return []

        # 4.根据 parent_id 批量查询父块
        async with AsyncSessionFactory() as session:
            repository = ParentChunkRepository(session)
            parent_chunks = await repository.list_by_ids(parent_ids)

        # 5.按照子块精排顺序组装父文档
        parent_chunk_map = {
            str(parent.id): parent
            for parent in parent_chunks
        }
        return [
            parent_chunk_map[parent_id]
            for parent_id in parent_ids
            if parent_id in parent_chunk_map  # 父块已缺失的跳过，避免 KeyError
        ]
