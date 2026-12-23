"""RAG知识库构建脚本：解析所有保险产品条款，构建父子块索引。

用法（在agent-service目录下执行）：
    uv run python scripts/ingest_rag.py
"""

import asyncio
import sys
from pathlib import Path

# app包未安装为依赖，需先把项目根目录加入sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Windows控制台默认GBK编码，日志中的emoji（如✅️）会触发UnicodeEncodeError
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

from langchain_postgres import PGVector

from app.core.config import settings
from app.core.logging import get_logger
from app.infra.database import AsyncSessionFactory, close_database
from app.infra.embeddings import create_embeddings
from app.modules.product.service import ProductService
from app.modules.rag.pipeline import RAGPipeline

logger = get_logger(__name__)

COLLECTION_NAME = "insurance_collection"
EMBEDDING_LENGTH = 1024  # text-embedding-v4 输出维度


async def main() -> None:
    # 1.初始化向量模型（阿里百炼 text-embedding-v4，自动分批）
    embeddings = create_embeddings()

    # 2.初始化PGVector VectorStore（首次运行会自动CREATE EXTENSION vector并建表）
    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=settings.db.vector_url,
        embedding_length=EMBEDDING_LENGTH,
        use_jsonb=True,
    )

    # 3.初始化Pipeline
    pipeline = RAGPipeline(vector_store)

    try:
        # 4.查询所有产品
        async with AsyncSessionFactory() as session:
            service = ProductService(session)
            products = await service.list_products()
        logger.info(f"共查询到{len(products)}个产品，开始构建RAG知识库~")

        # 5.逐个产品构建知识库（先删旧块再新增，可重复执行）
        for i, product in enumerate(products, 1):
            logger.info(f"({i}/{len(products)}) 正在处理：{product.name}")
            await pipeline.ingest(product)

        logger.info("RAG知识库构建完成✅️")
    finally:
        pipeline.close()
        await close_database()


if __name__ == "__main__":
    asyncio.run(main())
