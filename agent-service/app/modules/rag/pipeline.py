from importlib.metadata import metadata
from pathlib import Path
from uuid import uuid4

from langchain_core.documents import Document
# from langchain_milvus import Milvus
from langchain_postgres import PGVector
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from mineru import MinerU
from sqlalchemy import create_engine, text

from app.core.config import APP_ROOT, settings
from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.modules.rag.models import ParentChunk
from app.modules.rag.repository import ParentChunkRepository
from app.core.logging import get_logger
from app.infra.chat_models import create_chat_model
logger = get_logger(__name__)


MARKDOWN_OPTIMIZATION_PROMPT = """
下面这份 Markdown 文档是从保险条款 PDF 解析得来，由于 PDF 中的各个小节是以表格形式存在，所以解析时出现错乱。你分析内容，帮我转为格式正确的 Markdown，特别是标题编号要正确。
- 标题等级要从 1 级标题开始，逐层增加，目录和文档名不计入标题等级。
- 输出结果中不要包含正文开始之前的部分。
- 输出结果只包含 Markdown 正文，不要解释或代码围栏。
- 不要修改保险条款。
""".strip()


class RAGPipeline:

    def __init__(self, vector_store: PGVector) -> None:
        self._vector_store = vector_store

        # 1.初始化文档解析工具
        self._mineru = MinerU(settings.rag.mineru_token)

        # 长条款（如 7.5 万字）优化后可达 4 万 token：qwen 系列上限 32768，deepseek 系列可给到 65536
        optimize_max_tokens = (
            32768 if settings.llm.dashscope_chat_model.lower().startswith("qwen") else 65536
        )
        self._model = create_chat_model(max_tokens=optimize_max_tokens)

        # 2.初始化文档切分工具
        self._markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
                ("###", "h3"),
                ("####", "h4"),
            ],
            strip_headers=True,
        )
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "；", ";", "，", ","],
            keep_separator="end",
        )
        logger.info("RAG Pipeline 初始化完成✅️")

    async def ingest(self, product: Product) -> None:
        # 1.解析并优化保险条款
        markdown = self._parse_and_optimize(product.clause_name)

        # 2.切分父块和子块
        parent_chunks, child_chunks = self._chunk(markdown, product)
        if not parent_chunks or not child_chunks:
            raise RuntimeError(
                f"条款切分结果为空：product_id={product.id}, markdown_len={len(markdown)}, "
                f"parents={len(parent_chunks)}, children={len(child_chunks)}"
            )

        # 3.子块存入Milvus
        self._save_child_chunks(product.id, child_chunks)

        # 4.父块存入PostgreSQL
        await self._save_parent_chunks(product.id, parent_chunks)

    def _parse_and_optimize(self, clause_name: str) -> str:
        # 1.使用MinerU解析PDF
        file_path = Path(APP_ROOT / "data" / "raw" / "kb" / clause_name)
        result = self._mineru.extract(str(file_path))

        # 2.使用大模型优化Markdown
        # response = self._model.invoke(
        #     [
        #         {"role": "system", "content": MARKDOWN_OPTIMIZATION_PROMPT},
        #         {"role": "user", "content": result.markdown},
        #     ]
        # )
        # 先不用大模型优化，省得每次token用完报错，材料还没切分完

        # content = response.content if isinstance(response.content, str) else str(response.content)
        # markdown = content.strip()

        markdown=result.markdown


        # metadata = response.response_metadata or {}

        # finish_reason = metadata.get("finish_reason")
        # if finish_reason == "length":
        #     raise RuntimeError(
        #         f"大模型优化条款 Markdown 被截断（max_tokens 用尽）：clause={clause_name}, "
        #         f"usage={getattr(response, 'usage_metadata', None)}"
        #     )
        # if not markdown:
        #     raise RuntimeError(
        #         f"大模型优化条款 Markdown 返回为空：clause={clause_name}, "
        #         f"finish_reason={finish_reason}, "
        #         f"usage={getattr(response, 'usage_metadata', None)}"
        #     )
        return markdown

    def _chunk(
        self,
        markdown: str,
        product: Product,
    ) -> tuple[list[ParentChunk], list[Document]]:
        # 1.按照Markdown标题切分父块
        sections = self._markdown_splitter.split_text(markdown)
        parent_chunks: list[ParentChunk] = []
        child_chunks: list[Document] = []

        # 2.遍历父块，继续切分子块
        logger.info("开始把父块切分成子块✅️")
        for section in sections:
            section_path = list(section.metadata.values())
            parent = ParentChunk(
                id=uuid4(),
                product_id=product.id,
                clause_name=product.clause_name,
                section_path=section_path,
                content=section.page_content,
            )
            parent_chunks.append(parent)

            # 子块通过parent_id关联父块
            section.metadata = {
                "product_id": product.id,
                "parent_id": str(parent.id),
            }
            children = self._child_splitter.split_documents([section])
            logger.info("子块切分完毕✅️")

            # 把章节路径拼接到子块正文中，补充语义上下文
            section_header = "\n".join(section_path) + "\n"
            for child in children:
                child.page_content = section_header + child.page_content
            child_chunks.extend(children)

        return parent_chunks, child_chunks

    def _save_child_chunks(
        self,
        product_id: int,
        child_chunks: list[Document],
    ) -> None:
        # 空列表调用 add_documents 会生成 INSERT ... DEFAULT VALUES，触发 id 非空约束报错
        if not child_chunks:
            raise ValueError(f"产品 {product_id} 没有可写入的子块，已中止（不会清空旧数据）")

        # Collection存在时，先删除该产品的旧子块
        # ====================Milvus的写法  start ===========================
        # if self._vector_store.client.has_collection(
        #     self._vector_store.collection_name
        # ):
        #     self._vector_store.delete(expr=f"product_id == {product_id}")
        # ====================Milvus的写法  end ===========================

        # ====================PGVector的写法  start ===========================
        _engine = create_engine(settings.db.vector_url)
        with _engine.begin() as conn:
            conn.execute(
                text("""
                     DELETE
                     FROM langchain_pg_embedding e USING langchain_pg_collection c
                     WHERE e.collection_id = c.uuid
                       AND c.name = :collection_name
                       AND e.cmetadata ->> 'product_id' = :product_id
                     """),
                {"collection_name": "insurance_collection", "product_id": str(product_id)},
            )
        # ====================PGVector的写法  end ===========================
        logger.info("开始向向量库存入子块✅️")

        # 再新增子块
        self._vector_store.add_documents(child_chunks)
        logger.info("子块存入完成✅️")

    async def _save_parent_chunks(
        self,
        product_id: int,
        parent_chunks: list[ParentChunk],
    ) -> None:
        async with AsyncSessionFactory() as session:
            async with session.begin():
                repository = ParentChunkRepository(session)
                logger.info("开始删除旧父块✅️")
                # 删除旧父块
                await repository.delete_by_product_id(product_id)
                # 添加新父块
                logger.info("开始添加新父块✅️")
                repository.add_all(parent_chunks)
                logger.info("父块存入完成✅️")

    def close(self):
        """关闭mineru连接"""

        self._mineru.close()