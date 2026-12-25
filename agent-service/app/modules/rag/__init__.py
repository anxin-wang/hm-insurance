from langchain_community.embeddings import DashScopeEmbeddings
# from langchain_milvus import BM25BuiltInFunction, Milvus
# from langchain_ollama import OllamaEmbeddings
from langchain_postgres import PGVector

from app.core.config import settings
from app.modules.rag.pipeline import RAGPipeline
from app.modules.rag.retriever_pg import ParentChunkRetriever

COLLECTION_NAME = "insurance_collection"
EMBEDDING_LENGTH = 1024  # text-embedding-v4 输出维度

# 1.初始化向量模型
_embeddings = DashScopeEmbeddings(
    model="text-embedding-v4",
    dashscope_api_key=settings.llm.dashscope_api_key,
)

# 2.初始化VectorStore
_vector_store = PGVector(
        embeddings=_embeddings,
        collection_name=COLLECTION_NAME,
        connection=settings.db.vector_url,
        embedding_length=EMBEDDING_LENGTH,
        use_jsonb=True,
    )

# 3.创建模块级Pipeline和Retriever
pipeline = RAGPipeline(_vector_store)
retriever = ParentChunkRetriever(_vector_store)


def close_rag() -> None:
    """关闭RAG组件"""
    pipeline.close()
    # PGVector 内部自建了 SQLAlchemy 引擎，释放连接池即可
    if _vector_store._engine is not None:
        _vector_store._engine.dispose()

__all__ = ['pipeline', 'retriever', 'close_rag']