"""对话模型封装：阿里百炼（DashScope）OpenAI 兼容模式。

为什么走 OpenAI 兼容模式：
1. 百炼的 /compatible-mode/v1 与 OpenAI 接口一致，直接用 ChatOpenAI 即可，支持流式与工具调用；
2. 原来的 DeepSeek key 余额不足（402），百炼 key 正常；
3. 注意 base_url 必须用 https://dashscope.aliyuncs.com/compatible-mode/v1，
   不能用 .env 里原来的 MaaS 网关地址（连不上/不转发 /chat/completions）。
"""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.core.config import settings


def create_chat_model(
    max_tokens: int | None = None,
    enable_thinking: bool = False,
) -> BaseChatModel:
    """创建百炼对话模型（默认 qwen-plus，可通过 DASHSCOPE_CHAT_MODEL 切换）。

    注意：qwen-plus 默认开启思考模式，会先把 max_tokens 大量消耗在 reasoning 上，
    长文本任务（如条款 Markdown 优化）可能把额度用完导致 content 为空。
    因此默认关闭思考模式；需要深度推理时可显式传 enable_thinking=True。
    """
    kwargs: dict = {}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if not enable_thinking:
        # 百炼兼容模式下 qwen / deepseek 系列都认 enable_thinking=False。
        # 默认思考模式会先把 max_tokens 大量消耗在 reasoning 上，
        # 长文本任务（如条款 Markdown 优化）可能额度用尽、content 为空。
        kwargs["extra_body"] = {"enable_thinking": False}

    return init_chat_model(
        model=settings.llm.dashscope_chat_model,
        model_provider="openai",  # 百炼兼容模式，底层为 ChatOpenAI
        api_key=settings.llm.dashscope_api_key,
        base_url=settings.llm.dashscope_base_url,
        **kwargs,
    )
