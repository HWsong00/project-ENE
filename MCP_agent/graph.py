"""
graph.py - 표준 ReAct 패턴 LangGraph

구조 (Standard ReAct):
  START → context_builder → agent ↔ tools → memory_manager → END

특징:
1. 단일 Agent가 Reasoning + Tool Calling + Final Answer 전부 담당
2. context_builder에서 페르소나 + 도구 지침 통합
3. persona_responder 제거 (ReAct 패턴 준수)
"""

from typing import TypedDict, Annotated, Sequence, List, Dict, Any, Optional, Type
from datetime import datetime
import asyncio

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

from memory import (
    MemoryRetriever,
    MemoryRepository,
    TextSummarizer,
    WindowTrimmer
)
from nodes import (
    ContextBuilderNode,
    ContextBuilderConfig,
    MemoryManagerNode,
    MemoryManagerConfig
)


# ============================================================
# State 정의
# ============================================================

class AgentState(TypedDict):
    """그래프 상태 정의"""

    # 메시지 (누적) - add_messages가 RemoveMessage 처리
    messages: Annotated[list[BaseMessage], add_messages]

    # 컨텍스트 빌더 출력
    system_prompt: str
    retrieved_memories: List[Dict[str, Any]]
    context_metadata: Dict[str, Any]

    # 사용자 정보
    user_id: str
    intimacy_level: int
    user_profile: Dict[str, Any]  # nickname, relation_type, first_meet_date 포함
    first_meet_date: str  # ISO 8601 형식의 첫 만남 날짜
    current_emotion: str  # 현재 감정 상태

# ============================================================
# Agent 노드
# ============================================================

class AgentNode:
    """
    Agent 노드

    context_builder가 만든 system_prompt를 사용하여 응답 생성
    유일한 LLM 호출 지점

    매 호출마다 도구를 fresh하게 바인딩 (Clova 호환)
    """

    def __init__(self, llm, tools: List, tool_fixer):
        """
        Args:
            llm: 도구가 바인딩되지 않은 raw LLM
            tools: 도구 리스트
            tool_fixer: 도구 스키마 변환 함수 (fix_clova_tool_schema)
        """
        self.llm = llm
        self.tools = tools
        self.tool_fixer = tool_fixer

    async def __call__(self, state: AgentState, config=None) -> Dict[str, Any]:
        """Agent 노드 실행"""
        messages = state.get("messages", [])
        system_prompt = state.get("system_prompt", "")

        # [PERSONA ENFORCEMENT] 도구 결과가 있을 경우 시스템 프롬프트에 리마인더 추가
        if messages and isinstance(messages[-1], ToolMessage):
            reminder = "\n\n⚠️ [중요] 도구 실행 결과가 수신되었습니다. 이제 위 [Persona] 말투와 규칙을 완벽하게 유지하며, 도구 결과를 자연스럽게 녹여서 답변해 주세요."
            system_prompt += reminder

        # 메시지 준비
        full_messages = []

        # 시스템 프롬프트 추가
        if system_prompt:
            full_messages.append(SystemMessage(content=system_prompt))

        # 전체 메시지 추가 (필터링 없음)
        for msg in messages:
            # ToolMessage는 도구 결과이므로 포함
            if isinstance(msg, ToolMessage):
                full_messages.append(msg)
            # AIMessage는 content가 있거나 tool_calls가 있으면 포함
            elif isinstance(msg, AIMessage):
                if msg.content or getattr(msg, 'tool_calls', None):
                    full_messages.append(msg)
            # HumanMessage는 content가 있으면 포함
            elif isinstance(msg, HumanMessage):
                if msg.content:
                    full_messages.append(msg)

        # 매 호출마다 fresh하게 도구 바인딩 (Clova 호환성)
        sanitized_tools = self.tool_fixer(self.tools)
        llm_with_tools = self.llm.bind_tools(sanitized_tools)

        # LLM 호출 with retry
        response = await self._invoke_with_retry(llm_with_tools, full_messages, config)

        # None 체크 - LLM이 None을 반환한 경우 기본 응답 생성
        if response is None:
            response = AIMessage(content="죄송해요, 응답을 생성하지 못했어요. 다시 시도해 주세요.")

        return {"messages": [response]}

    async def _invoke_with_retry(self, llm_with_tools, messages: List, config=None):
        """
        LLM 호출 (1회 재시도 후 graceful 실패)
        """
        try:
            return await llm_with_tools.ainvoke(messages, config)
        except Exception as e:
            # Rate limit인 경우 3초 후 1회만 재시도
            if "429" in str(e) or "rate" in str(e).lower():
                await asyncio.sleep(3)
                try:
                    return await llm_with_tools.ainvoke(messages, config)
                except Exception:
                    return AIMessage(content="잠시 요청이 많아요. 다시 말해줄래요?")
            # 다른 에러의 경우도 fallback 응답 반환
            return AIMessage(content=f"요청 처리 중 문제가 발생했어요: {str(e)[:100]}")


# ============================================================
# 라우팅 함수
# ============================================================

def route_after_agent(state: AgentState) -> str:
    """
    Agent 응답 후 라우팅 (Standard ReAct)

    Returns:
        "safe_tools" | "sensitive_tools" | "memory_manager"
    """
    messages = state.get("messages", [])

    if not messages:
        return "memory_manager"

    last_message = messages[-1]

    if not isinstance(last_message, AIMessage):
        return "memory_manager"

    tool_calls = getattr(last_message, "tool_calls", None)

    if not tool_calls:
        # 도구 호출 없음 = 최종 응답 → memory_manager로 이동
        return "memory_manager"

    # 도구 분류
    called_names = [tc.get("name", "") for tc in tool_calls]

    # 민감한 도구 목록
    SENSITIVE_TOOLS = {
        "send_message",
        "read_messages",
        "add_reaction",
        "channels_list",
        "conversations_history",
        "conversations_add_message"
    }

    if any(name in SENSITIVE_TOOLS for name in called_names):
        return "sensitive_tools"

    return "safe_tools"


# ============================================================
# 그래프 빌더
# ============================================================

def create_graph(
    llm,
    safe_tools: List,
    sensitive_tools: List,
    tool_fixer,
    retriever: MemoryRetriever,
    repository: MemoryRepository,
    summarizer: TextSummarizer,
    window_trimmer: WindowTrimmer,
    persona_manager_cls: Type,
    checkpointer: Optional[AsyncSqliteSaver] = None,
    context_config: Optional[ContextBuilderConfig] = None,
    memory_config: Optional[MemoryManagerConfig] = None
):
    """
    Standard ReAct LangGraph 생성

    Args:
        llm: 도구 바인딩되지 않은 raw LLM
        safe_tools: 안전한 도구 리스트
        sensitive_tools: 민감한 도구 리스트 (HITL 필요)
        tool_fixer: 도구 스키마 변환 함수
        retriever: 메모리 검색 인터페이스
        repository: 메모리 저장 인터페이스
        summarizer: 요약 인터페이스
        window_trimmer: 슬라이딩 윈도우 인터페이스
        persona_manager_cls: PersonaManager 클래스
        checkpointer: 체크포인터 (세션 저장)
        context_config: 컨텍스트 빌더 설정
        memory_config: 메모리 관리 설정

    Returns:
        컴파일된 StateGraph
    """

    # 모든 도구 합치기
    all_tools = safe_tools + sensitive_tools

    # 노드 인스턴스 생성
    context_builder = ContextBuilderNode(
        retriever=retriever,
        persona_manager_cls=persona_manager_cls,
        config=context_config
    )

    # AgentNode에 raw LLM, tools, tool_fixer 전달 (매 호출마다 fresh binding)
    agent = AgentNode(llm=llm, tools=all_tools, tool_fixer=tool_fixer)

    safe_tool_node = ToolNode(safe_tools)
    sensitive_tool_node = ToolNode(sensitive_tools)

    memory_manager = MemoryManagerNode(
        window_trimmer=window_trimmer,
        summarizer=summarizer,
        repository=repository,
        config=memory_config
    )

    # 그래프 정의
    workflow = StateGraph(AgentState)

    # 노드 추가
    workflow.add_node("context_builder", context_builder)
    workflow.add_node("agent", agent)
    workflow.add_node("safe_tools", safe_tool_node)
    workflow.add_node("sensitive_tools", sensitive_tool_node)
    workflow.add_node("memory_manager", memory_manager)

    # 엣지 정의
    workflow.add_edge(START, "context_builder")
    workflow.add_edge("context_builder", "agent")

    # 조건부 라우팅 (Standard ReAct)
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "safe_tools": "safe_tools",
            "sensitive_tools": "sensitive_tools",
            "memory_manager": "memory_manager"
        }
    )

    # 도구 실행 후 agent로 복귀
    workflow.add_edge("safe_tools", "agent")
    workflow.add_edge("sensitive_tools", "agent")

    # 메모리 관리 후 종료
    workflow.add_edge("memory_manager", END)

    # 컴파일
    compile_kwargs = {}
    if checkpointer:
        compile_kwargs["checkpointer"] = checkpointer

    return workflow.compile(**compile_kwargs)


# ============================================================
# 편의 함수
# ============================================================

async def create_graph_with_memory_system(
    llm,
    safe_tools: List,
    sensitive_tools: List,
    tool_fixer,
    persona_manager_cls: Type,
    api_key: str,
    request_id: str,
    host: str = 'clovastudio.stream.ntruss.com',
    persist_directory: str = "./chroma_db",
    sqlite_path: str = "memory.sqlite"
):
    """
    메모리 시스템과 함께 그래프 생성

    모든 의존성을 자동으로 설정
    """
    from memory import create_memory_system

    # 메모리 시스템 생성
    memory_system = create_memory_system(
        api_key=api_key,
        request_id=request_id,
        host=host,
        persist_directory=persist_directory
    )

    # 체크포인터 생성
    checkpointer = AsyncSqliteSaver.from_conn_string(sqlite_path)

    # 그래프 생성
    return create_graph(
        llm=llm,
        safe_tools=safe_tools,
        sensitive_tools=sensitive_tools,
        tool_fixer=tool_fixer,
        retriever=memory_system["retriever"],
        repository=memory_system["repository"],
        summarizer=memory_system["summarizer"],
        window_trimmer=memory_system["window_trimmer"],
        persona_manager_cls=persona_manager_cls,
        checkpointer=checkpointer
    )


# ============================================================
# 사용 예시
# ============================================================

async def example_usage():
    """사용 예시"""

    print("=== Standard ReAct Graph Architecture ===")
    print("""
    START
      │
      ▼
    ┌─────────────────────────────────────┐
    │         context_builder             │
    │  (검색 + 페르소나 + 도구 프롬프트)   │
    └────────────────┬────────────────────┘
                     │
                     ▼
              ┌─────────────┐
              │    agent    │◄─────────────┐
              │ (LLM+Tools) │              │
              └──────┬──────┘              │
                     │                     │
               tool_calls?                 │
              ┌──────┴──────┐              │
              │             │              │
             Yes           No              │
              │             │              │
              ▼             ▼              │
       ┌──────────┐  ┌──────────────┐     │
       │  tools   │  │memory_manager│     │
       └────┬─────┘  └──────┬───────┘     │
            │               │             │
            └───────────────┼─────────────┘
                            │
                            ▼
                           END

    특징:
    - 단일 Agent가 Reasoning + Tool + Final Answer 담당
    - 페르소나는 context_builder의 system_prompt에 통합
    - 표준 ReAct 패턴 준수
    """)


if __name__ == "__main__":
    import asyncio
    asyncio.run(example_usage())
