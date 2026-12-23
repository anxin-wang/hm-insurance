"""向量模型封装：阿里百炼 text-embedding-v4，显式分批调用，避免单次请求条数超限。"""

from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.embeddings import Embeddings

from app.core.config import settings


class BatchedEmbeddings(Embeddings):
    """包装任意 Embeddings：embed_documents 按 batch_size 分批请求，并保持返回顺序。"""

    def __init__(self, embeddings: Embeddings, batch_size: int = 10) -> None:
        self._embeddings = embeddings
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embeddings.embed_documents(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embeddings.embed_query(text)


def create_embeddings(
    model: str = "text-embedding-v4",
    batch_size: int = 10,
) -> BatchedEmbeddings:
    """创建阿里百炼向量模型（默认 text-embedding-v4，输出 1024 维）。

    百炼要求单次请求的文本条数有上限（本账号实测上限 20 条）。
    langchain_community 只对内置模型名做了分批（未登记的新模型名会按 25 条/批发送），
    所以这里不依赖它，统一由 BatchedEmbeddings 按 batch_size 分批。
    """
    return BatchedEmbeddings(
        DashScopeEmbeddings(
            model=model,
            dashscope_api_key=settings.llm.dashscope_api_key,
        ),
        batch_size=batch_size,
    )
