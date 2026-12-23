"""阿里百炼重排（rerank）封装。

在 RAG 中的位置：pgvector 粗召回（多拿一些，如 k=20）→ 本模块精排 → 取前 top_n 条。
注意：rerank 不是向量库的能力，pgvector 只负责相似度召回，精排由这里完成。

为什么不用 langchain_community 的 DashScopeRerank：
1. 它的初始化校验器会无条件把 model 覆写成 gte_rerank（当前网关 404）；
2. 直接传 api_key= 会被 pydantic 的 extra_forbidden 拒绝。
所以这里直接使用 dashscope SDK（本账号实测可用模型：qwen3-rerank）。
"""

import asyncio
from dataclasses import dataclass

import dashscope
from langchain_core.documents import Document

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

DEFAULT_RERANK_MODEL = "qwen3-rerank"


@dataclass
class RerankResult:
    """单条重排结果：原始下标 + 相关性得分（越大越相关）。"""

    index: int
    relevance_score: float


class DashScopeReranker:
    """百炼重排器，同步 / 异步两套方法，内部保持原始候选顺序的下标映射。"""

    def __init__(self, model: str = DEFAULT_RERANK_MODEL, top_n: int = 5) -> None:
        self.model = model
        self.top_n = top_n

    def _call(self, query: str, documents: list[str], top_n: int) -> list[RerankResult]:
        response = dashscope.TextReRank.call(
            model=self.model,
            query=query,
            documents=documents,
            top_n=top_n,
            return_documents=False,
            api_key=settings.llm.dashscope_api_key,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"百炼重排调用失败：status_code={response.status_code}, "
                f"code={getattr(response, 'code', None)}, message={getattr(response, 'message', None)}"
            )
        return [
            RerankResult(index=item.index, relevance_score=item.relevance_score)
            for item in response.output.results
        ]

    def rerank_results(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[RerankResult]:
        """对纯文本候选重排，返回按相关性降序的 RerankResult 列表。"""
        if not documents:
            return []
        top_n = top_n or self.top_n
        # top_n 不能超过候选条数，否则接口可能报参数错误
        top_n = min(top_n, len(documents))
        results = self._call(query, documents, top_n)
        logger.info(
            f"重排完成：候选 {len(documents)} 条 → 保留 {len(results)} 条（model={self.model}）"
        )
        return results

    async def arerank_results(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[RerankResult]:
        """异步版本：SDK 是同步阻塞调用，放线程池里跑，避免阻塞事件循环。"""
        return await asyncio.to_thread(self.rerank_results, query, documents, top_n)

    def rerank_documents(
        self,
        query: str,
        documents: list[Document],
        top_n: int | None = None,
    ) -> list[Document]:
        """对 Document 候选重排，返回新的 Document（metadata 里附带 rerank_score）。"""
        if not documents:
            return []
        results = self.rerank_results(
            query,
            [doc.page_content for doc in documents],
            top_n=top_n,
        )
        reranked: list[Document] = []
        for result in results:
            source = documents[result.index]
            reranked.append(
                source.model_copy(
                    update={
                        "metadata": {
                            **source.metadata,
                            "rerank_score": result.relevance_score,
                        }
                    }
                )
            )
        return reranked

    async def arerank_documents(
        self,
        query: str,
        documents: list[Document],
        top_n: int | None = None,
    ) -> list[Document]:
        """异步版本，给 async 的检索链路用。"""
        return await asyncio.to_thread(self.rerank_documents, query, documents, top_n)


def create_reranker(
    top_n: int = 5,
    model: str = DEFAULT_RERANK_MODEL,
) -> DashScopeReranker:
    """创建百炼重排器（默认 qwen3-rerank，取前 5）。"""
    return DashScopeReranker(model=model, top_n=top_n)
