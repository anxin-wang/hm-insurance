from fastapi.sse import ServerSentEvent
from langchain_core.messages import HumanMessage, AIMessage
from langfuse.langchain import CallbackHandler
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.schemas import InsuranceAgentContext
from app.core.logging import get_logger
from app.modules.chat.schemas import ChatRequest
from app.modules.chat_thread.exceptions import ChatThreadNotFoundError
from app.modules.chat_thread.repository import ChatThreadRepository

handler = CallbackHandler()
logger = get_logger(__name__)
class ChatService:
    def __init__(self, session: AsyncSession, agent: CompiledStateGraph):
        self.repository = ChatThreadRepository(session)
        self.agent = agent


    async def chat_stream(
        self,
        user_id: int,
        request: ChatRequest,
    ) -> str:
        # 1.校验会话是否属于当前用户
        thread = await self.repository.find_owned(
            request.thread_id,
            user_id,
        )
        if thread is None:
            raise ChatThreadNotFoundError

        # 2.调用Agent
        # 2.1.消息输入
        _input = {"messages": [HumanMessage(content=request.message)]}
        # 2.2.会话ID
        config = {"configurable": {"thread_id": str(request.thread_id)},"callbacks":[handler]}
        context = InsuranceAgentContext(user_id=user_id)


        # # 2.3.调用
        # result = await self.agent.ainvoke(_input, config)
        #
        # # 3.取出最后一条AI消息
        # ai_message = result["messages"][-1]
        # return ai_message.content


        # 2.3.使用v3协议获取异步事件流
        stream = await self.agent.astream_events(
            _input,
            config,
            context=context,
            version="v3",
        )

        # 2.4.只读取消息中的文本增量
        # async for message in stream.messages:
        #     async for text in message.text:
        #         yield ServerSentEvent(data=text, event="message")

        # 子agent的消息也能流式输出，需要手动解析stream
        async for event in stream:
            method = event['method']
            # 判断事件类型，可以是messages、interrupts等等
            if method == 'messages':
                data = event['params']['data'][0]
                # 如果是自己手动拼的消息，类型为AIMessage
                print(f"要输出的内容是{data}")
                if isinstance(data, AIMessage):
                    yield ServerSentEvent(data=data.text, event="message")
                # 模型产生的消息
                elif data.get('delta') and data['delta'].get('text'):
                    yield ServerSentEvent(
                        data=data['delta'].get('text'),
                        event="message"
                    )

        # 2.4.返回结束标识
        yield ServerSentEvent(data="[DONE]", event="done")