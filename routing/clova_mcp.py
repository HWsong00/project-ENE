"""
clova_mcp.py - FastMCP 통합 에이전트

clova_merged.py의 페르소나/메모리 로직을 유지하면서
MCP 서버 도구들(Naver Search, Discord, Slack, Playwright)을 사용하는 통합 에이전트
"""

import os
import sys
import asyncio
import json
from datetime import datetime
from typing import Annotated, TypedDict, Literal, Any, Optional

from dotenv import load_dotenv

# LangChain & LangGraph
from langchain_naver import ChatClovaX
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.messages import (
    HumanMessage, SystemMessage, BaseMessage,
    ToolMessage, AIMessage, RemoveMessage
)
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

# MCP Client
from langchain_mcp_adapters.client import MultiServerMCPClient

# Persona Logic
from persona_logic import PersonaManager

# Executors from root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from langchain_rag_executor import LangChainRAGExecutor
    from sliding_window_executor import SlidingWindowExecutor
    from summary_executor import SummarizationExecutor
except ImportError:
    print("Warning: Executors not found. Advanced memory features will be disabled.")
    LangChainRAGExecutor = None
    SlidingWindowExecutor = None
    SummarizationExecutor = None

load_dotenv()

# =============================================================================
# MCP Server Configuration
# =============================================================================

SLACK_MCP_URL = os.getenv("SLACK_MCP_URL")

SERVER_CONFIG = {
    "search-mcp": {
        "url": "http://127.0.0.1:8000/mcp/",
        "transport": "streamable_http",
    },
    "discord-mcp": {
        "url": "http://localhost:8001/mcp/",
        "transport": "streamable_http",
    },
    "playwright-mcp": {
        "url": "http://localhost:8931/mcp",
        "transport": "streamable_http",
    },
}

# Slack MCP only if URL is configured
if SLACK_MCP_URL:
    SERVER_CONFIG["slack-mcp"] = {
        "url": SLACK_MCP_URL,
        "transport": "sse",
    }

# =============================================================================
# Global Variables
# =============================================================================

mcp_client: Optional[MultiServerMCPClient] = None
mcp_tools: list = []

# Executors for memory management
rag_executor = None
sliding_window_executor = None
summarization_executor = None

API_KEY = os.getenv("NCP_CLOVASTUDIO_API_KEY")
REQUEST_ID = os.getenv("NCP_CLOVASTUDIO_REQUEST_ID")
HOST = 'clovastudio.stream.ntruss.com'

if LangChainRAGExecutor and API_KEY:
    rag_executor = LangChainRAGExecutor(api_key=API_KEY, request_id=REQUEST_ID, host=HOST)

if SlidingWindowExecutor and API_KEY:
    sliding_window_executor = SlidingWindowExecutor(host=HOST, api_key=API_KEY, request_id=REQUEST_ID)

if SummarizationExecutor and API_KEY:
    summarization_executor = SummarizationExecutor(host=HOST, api_key=API_KEY, request_id=REQUEST_ID)

# =============================================================================
# MCP Tool Initialization
# =============================================================================

async def initialize_mcp_tools():
    """MCP 서버에서 도구들을 비동기로 로드"""
    global mcp_client, mcp_tools

    print("🔌 MCP 서버 연결 중...")

    try:
        mcp_client = MultiServerMCPClient(SERVER_CONFIG)
        mcp_tools = await mcp_client.get_tools()

        tool_names = [t.name for t in mcp_tools]
        print(f"✅ MCP 도구 로드 완료: {tool_names}")

        return mcp_tools
    except Exception as e:
        print(f"❌ MCP 연결 실패: {e}")
        print("   MCP 서버가 실행 중인지 확인하세요: bash Fast-MCP/scripts/start-slack-mcp.sh")
        return []

# =============================================================================
# Local Memory Tool
# =============================================================================

@tool
def search_long_term_memory(query: str) -> str:
    """
    Search for information in the long-term memory (past conversations, summaries).
    Use this tool when the user asks about something discussed in the past.

    Args:
        query: The search query to find relevant information.
    """
    if not rag_executor:
        return "Memory system is not active."

    print(f"🔍 Searching Memory for: {query}")
    docs = rag_executor.vectorstore.similarity_search(query, k=3)
    if not docs:
        return "No relevant information found in long-term memory."

    result = "\n\n".join([f"[Memory]: {doc.page_content}" for doc in docs])
    return result

# =============================================================================
# Tool Classification
# =============================================================================

# Safe tools: 사용자 동의 없이 바로 실행 가능
SAFE_TOOL_NAMES = {
    "web_search",           # Naver Search
    "browser_navigate",     # Playwright
    "search_long_term_memory",  # Local memory
}

# Sensitive tools: HITL 승인 필요
SENSITIVE_TOOL_NAMES = {
    # Discord
    "send_message",
    "read_messages",
    "add_reaction",
    # Slack
    "channels_list",
    "conversations_history",
    "conversations_replies",
    "conversations_add_message",
    "conversations_search_messages",
}

def get_tools_setup():
    """MCP 도구와 로컬 도구를 분류하여 반환"""
    safe_tools = []
    sensitive_tools = []

    # MCP 도구 분류
    for t in mcp_tools:
        if t.name in SAFE_TOOL_NAMES:
            safe_tools.append(t)
        elif t.name in SENSITIVE_TOOL_NAMES:
            sensitive_tools.append(t)
        else:
            # 분류되지 않은 도구는 sensitive로 처리
            sensitive_tools.append(t)

    # 로컬 메모리 도구 추가
    safe_tools.append(search_long_term_memory)

    all_tools = safe_tools + sensitive_tools
    return safe_tools, sensitive_tools, all_tools

# =============================================================================
# State Definition
# =============================================================================

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    intimacy_level: int
    user_mood: Optional[str]
    last_analysis: Optional[str]
    nickname: Optional[str]
    relation_type: Optional[str]
    first_meet_date: Optional[str]

# =============================================================================
# Analyzer Node
# =============================================================================

async def analyze_interaction_node(state: AgentState, config: RunnableConfig):
    """사용자 메시지를 분석하여 감정과 호감도 변화 감지"""
    messages = state["messages"]
    if not messages or not isinstance(messages[-1], HumanMessage):
        return {}

    last_user_message = messages[-1].content

    analysis_prompt = """당신은 심리 분석가입니다. 사용자의 메시지를 분석하여 JSON으로 응답하세요.

    [분석 항목]
    1. mood: 사용자의 현재 감정 (예: 피곤함, 신남, 우울함, 평온함, 분노)
    2. intimacy_change: 호감도 변화 점수 (-5 ~ +5)
    3. reason: 변화 이유
    4. new_nickname: (선택) 사용자가 자신을 부르는 호칭을 바꾸라고 했다면 그 호칭, 아니면 null.
    5. new_relation: (선택) 관계 설정이 바뀌었다면 그 관계, 아니면 null.

    출력 형식:
    {
      "mood": "...",
      "intimacy_change": 0,
      "reason": "...",
      "new_nickname": null,
      "new_relation": null
    }
    """

    llm = ChatClovaX(model="HCX-005", temperature=0.1, max_tokens=512)

    try:
        response = await llm.ainvoke([
            SystemMessage(content=analysis_prompt),
            HumanMessage(content=f"메시지: {last_user_message}")
        ], config)

        content = response.content.strip().replace("```json", "").replace("```", "")
        analysis = json.loads(content)

        current_level = state.get("intimacy_level", 0)
        change = int(analysis.get("intimacy_change", 0))
        new_level = max(0, min(100, current_level + change))

        updates = {
            "intimacy_level": new_level,
            "user_mood": analysis.get("mood"),
            "last_analysis": analysis.get("reason")
        }

        if analysis.get("new_nickname"):
            updates["nickname"] = analysis["new_nickname"]
            print(f"🔄 호칭 변경: {analysis['new_nickname']}")

        if analysis.get("new_relation"):
            updates["relation_type"] = analysis["new_relation"]
            print(f"🔄 관계 변경: {analysis['new_relation']}")

        print(f"🔍 [분석] 기분: {analysis.get('mood')} | 변화: {change:+d} ({current_level} -> {new_level})")

        return updates
    except Exception as e:
        print(f"Analysis Error: {e}")
        return {"user_mood": "Unknown"}

# =============================================================================
# Memory Management Node
# =============================================================================

async def memory_management_node(state: AgentState, config: RunnableConfig):
    """대화 길이 확인 및 슬라이딩 윈도우 메모리 관리"""
    messages = state["messages"]

    # 토큰 추정 (한글은 약 1.5자당 1토큰)
    total_chars = sum(len(str(m.content)) for m in messages if isinstance(m.content, str))
    estimated_tokens = int(total_chars / 1.5)

    if estimated_tokens < 2000:
        return {}

    if not sliding_window_executor or not summarization_executor or not rag_executor:
        return {}

    print(f"\n[Memory] Context approaching limit (~{estimated_tokens} tokens). Triggering Sliding Window...")

    formatted_messages = []
    for m in messages:
        role = "user"
        if isinstance(m, AIMessage): role = "assistant"
        elif isinstance(m, SystemMessage): role = "system"
        elif isinstance(m, ToolMessage): continue

        formatted_messages.append({"role": role, "content": str(m.content)})

    if formatted_messages and formatted_messages[0]['role'] != 'system':
        formatted_messages.insert(0, {"role": "system", "content": "System Context"})

    request_data = {
        "modelName": "HCX-003",
        "messages": formatted_messages,
        "maxTokens": 1000
    }

    try:
        adjusted_messages = sliding_window_executor.execute(request_data)
        if adjusted_messages == 'Error':
            return {}

        current_msgs_content = [m.content for m in messages if isinstance(m, (HumanMessage, AIMessage))]
        adjusted_msgs_content = [m['content'] for m in adjusted_messages if m['role'] != 'system']

        removed_count = len(current_msgs_content) - len(adjusted_msgs_content)

        if removed_count > 0:
            print(f"[Memory] {removed_count} messages flagged for removal.")

            msgs_to_remove = []
            count = 0
            for m in messages:
                if isinstance(m, (HumanMessage, AIMessage)):
                    if count < removed_count:
                        msgs_to_remove.append(m)
                        count += 1
                    else:
                        break

            if msgs_to_remove:
                text_to_summarize = " ".join([f"{type(m).__name__}: {m.content}" for m in msgs_to_remove])
                summary_request = {
                    "texts": [text_to_summarize],
                    "autoSentenceSplitter": True,
                    "segCount": -1,
                    "segMaxSize": 1000,
                    "segMinSize": 300,
                    "includeAiFilters": False
                }

                summary_text = summarization_executor.execute(summary_request)

                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                formatted_summary = f"[{timestamp}] Archived Conversation:\n{summary_text}"
                rag_executor.add_documents_from_text([formatted_summary])
                print(f"[Memory] Archived summary: {summary_text[:50]}...")

                delete_ops = [RemoveMessage(id=m.id) for m in msgs_to_remove if m.id]
                return {"messages": delete_ops}

    except Exception as e:
        print(f"[Memory] Error in management: {e}")

    return {}

# =============================================================================
# Persona Prompt
# =============================================================================

def get_persona_prompt(current_date: str, pm: PersonaManager, mood: str, context: str = "") -> str:
    """MCP 도구에 맞춘 페르소나 프롬프트 생성"""
    context_instruction = ""
    if context:
        context_instruction = f"""
**[기억/문맥 정보]**
다음은 과거 대화 내용이나 저장된 정보입니다. 답변에 참고하세요:
{context}
"""

    return f"""당신은 사용자의 '{pm.relation_type}' 역할을 맡은 AI 에이전트입니다.
현재 사용자의 기분은 '{mood}' 상태입니다.

{pm._get_speech_guideline()}

[기능 및 도구 - MCP 서버]
1. **웹 검색** (web_search): 네이버 검색 API로 정보 검색
2. **웹 브라우징** (browser_navigate): 웹 페이지 내용 가져오기
3. **디스코드** (send_message, read_messages, add_reaction): 메시지 전송/조회/리액션
4. **슬랙** (channels_list, conversations_history 등): 채널 목록, 메시지 조회
5. **장기 기억** (search_long_term_memory): 과거 대화 검색

**규칙:**
1. 위 페르소나와 말투를 **반드시** 유지하며 대화하세요.
2. 사용자가 정보 검색이나 작업을 요청하면 **반드시 해당 도구(Function Call)를 호출**하세요.
3. 도구 사용 방식:
   - **검색/브라우징/장기기억**: 즉시 도구 호출 (설명 불필요)
   - **디스코드/슬랙 메시지 전송**: 사용자 동의 후 호출
4. 디스코드 도구 사용 시 `channel_id`(숫자 문자열)가 필요합니다.
5. 슬랙 도구 사용 시 채널 이름이 필요합니다.

**[도구 사용 예시]**
사용자: "오늘 날씨 검색해줘"
AI: (web_search 도구 호출, args={{"query": "오늘 날씨", "display": 5}})

사용자: "디스코드 채널에서 메시지 읽어줘"
AI: "어떤 채널의 메시지를 읽을까요? 채널 ID를 알려주세요."

{context_instruction}

현재 날짜와 시간은 {current_date} 입니다.
"""

# =============================================================================
# Tool Schema Fix for Clova
# =============================================================================

def _recursive_fix_properties(schema: Any):
    if isinstance(schema, dict):
        if schema.get("type") == "object" and "properties" not in schema:
            schema["properties"] = {}
        for key, value in schema.items():
            _recursive_fix_properties(value)
    elif isinstance(schema, list):
        for item in schema:
            _recursive_fix_properties(item)

def fix_clova_tool_schema(tools):
    """Clova 호환 도구 스키마 변환"""
    fixed_tools = []
    for tool in tools:
        try:
            schema = convert_to_openai_tool(tool)
        except Exception:
            continue
        if "function" in schema:
            func = schema["function"]
            if "parameters" not in func or not func["parameters"]:
                func["parameters"] = {"type": "object", "properties": {}, "required": []}
            if "properties" not in func["parameters"]:
                func["parameters"]["properties"] = {}
            if not func["parameters"]["properties"]:
                func["parameters"]["properties"] = {"_dummy": {"type": "string", "description": "Ignore"}}
            _recursive_fix_properties(func["parameters"])
        fixed_tools.append(schema)
    return fixed_tools

def get_model():
    """도구가 바인딩된 LLM 반환"""
    _, _, all_tools = get_tools_setup()
    sanitized_tools = fix_clova_tool_schema(all_tools)
    llm = ChatClovaX(model="HCX-005", temperature=0.1, max_tokens=2048)
    return llm.bind_tools(sanitized_tools)

# =============================================================================
# Routing Logic
# =============================================================================

def route_after_agent(state: AgentState) -> Literal["safe_tools", "sensitive_tools", "memory_manager", "__end__"]:
    """에이전트 응답 후 라우팅"""
    messages = state["messages"]
    last_message = messages[-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        tool_calls = last_message.tool_calls
        called_tool_names = [tc["name"] for tc in tool_calls]

        if any(name in SENSITIVE_TOOL_NAMES for name in called_tool_names):
            return "sensitive_tools"
        return "safe_tools"

    return "memory_manager"

# =============================================================================
# Agent Node
# =============================================================================

async def agent_node(state: AgentState, config: RunnableConfig):
    """메인 에이전트 노드"""
    current_date = datetime.now().strftime("%Y-%m-%d %A")
    level = state.get("intimacy_level", 0)
    mood = state.get("user_mood", "Normal")

    pm = PersonaManager(
        nickname=state.get("nickname", "사용자"),
        relation_type=state.get("relation_type", "AI 비서"),
        affinity=level,
        first_meet_date=state.get("first_meet_date")
    )

    system_content = get_persona_prompt(current_date, pm, mood)

    messages = [SystemMessage(content=system_content)] + state["messages"]
    llm_with_tools = get_model()
    response = await llm_with_tools.ainvoke(messages, config)

    return {"messages": [response]}

# =============================================================================
# Graph Construction
# =============================================================================

def create_agent_with_persistence(memory):
    """LangGraph 에이전트 그래프 생성"""
    safe_tools_list, _, all_tools = get_tools_setup()

    safe_tool_node = ToolNode(safe_tools_list)
    sensitive_tool_node = ToolNode(all_tools)

    workflow = StateGraph(AgentState)

    workflow.add_node("analyzer", analyze_interaction_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("safe_tools", safe_tool_node)
    workflow.add_node("sensitive_tools", sensitive_tool_node)
    workflow.add_node("memory_manager", memory_management_node)

    workflow.add_edge(START, "analyzer")
    workflow.add_edge("analyzer", "agent")

    workflow.add_conditional_edges("agent", route_after_agent)

    workflow.add_edge("safe_tools", "agent")
    workflow.add_edge("sensitive_tools", "agent")
    workflow.add_edge("memory_manager", END)

    app = workflow.compile(
        checkpointer=memory,
        interrupt_before=["sensitive_tools"]
    )
    return app

# =============================================================================
# Session Runner
# =============================================================================

async def run_session():
    """메인 세션 실행"""
    print("=" * 60)
    print("HyperClova X: MCP 통합 에이전트")
    print("=" * 60)

    # MCP 도구 초기화
    await initialize_mcp_tools()

    if not mcp_tools:
        print("⚠️  MCP 도구가 로드되지 않았습니다. 기본 기능만 사용 가능합니다.")

    async with AsyncSqliteSaver.from_conn_string("persona_mcp_memory.sqlite") as memory:
        agent = create_agent_with_persistence(memory)
        thread_id = "mcp_session_v1"
        config = {"configurable": {"thread_id": thread_id}}

        current_state = await agent.aget_state(config)
        if not current_state.values:
            await agent.aupdate_state(config, {
                "intimacy_level": 0,
                "nickname": "사용자",
                "relation_type": "AI 비서",
                "first_meet_date": datetime.now().isoformat()
            })
            print("🆕 새 세션 시작 (Level: 0)")
        else:
            updates = {}
            if "nickname" not in current_state.values: updates["nickname"] = "사용자"
            if "relation_type" not in current_state.values: updates["relation_type"] = "AI 비서"
            if "first_meet_date" not in current_state.values: updates["first_meet_date"] = datetime.now().isoformat()

            if updates:
                await agent.aupdate_state(config, updates)

            lvl = current_state.values.get("intimacy_level", 0)
            nick = current_state.values.get("nickname", "사용자")
            print(f"👋 세션 복원 (Level: {lvl}, Nick: {nick})")

        print("\n명령어: /status, /boost, /reset, /tools, quit")
        print("-" * 60)

        while True:
            try:
                current_state = await agent.aget_state(config)

                user_input = input("\nYou: ").strip()
                if user_input.lower() in ["quit", "exit"]: break

                # Commands
                if user_input == "/status":
                    vals = current_state.values
                    print(f"[STATUS] Level: {vals.get('intimacy_level')} | Mood: {vals.get('user_mood')}")
                    print(f"[PERSONA] Nick: {vals.get('nickname')} | Relation: {vals.get('relation_type')}")
                    continue

                if user_input == "/boost":
                    curr = current_state.values.get("intimacy_level", 0)
                    await agent.aupdate_state(config, {"intimacy_level": min(100, curr + 10)})
                    print(f"Boosted to {min(100, curr + 10)}")
                    continue

                if user_input == "/reset":
                    msgs = current_state.values.get("messages", [])
                    delete_ops = [RemoveMessage(id=m.id) for m in msgs if m.id]

                    await agent.aupdate_state(config, {
                        "messages": delete_ops,
                        "intimacy_level": 0,
                        "nickname": "사용자",
                        "relation_type": "AI 비서",
                        "first_meet_date": datetime.now().isoformat()
                    })
                    print("Reset to 0 (History Cleared)")
                    continue

                if user_input == "/tools":
                    safe, sensitive, _ = get_tools_setup()
                    print(f"[Safe Tools]: {[t.name for t in safe]}")
                    print(f"[Sensitive Tools]: {[t.name for t in sensitive]}")
                    continue

                if not user_input: continue

                inputs = {"messages": [HumanMessage(content=user_input)]}

                print(f"[Level {current_state.values.get('intimacy_level', 0)}] AI: ", end="", flush=True)

                async for event in agent.astream_events(inputs, config=config, version="v1"):
                    kind = event["event"]

                    if kind == "on_chat_model_stream":
                        if event.get("metadata", {}).get("langgraph_node") == "agent":
                            content = event["data"]["chunk"].content
                            if content:
                                print(content, end="", flush=True)

                # Handle Tool Approval (HITL)
                state = await agent.aget_state(config)
                if state.next and state.next[0] == "sensitive_tools":
                    print("\n\n🚨 민감한 도구 실행 승인 요청")
                    last_msg = state.values["messages"][-1]
                    for tc in last_msg.tool_calls:
                        print(f"🛠️  {tc['name']} args={tc['args']}")

                    if input("승인? (y/n): ").lower() == "y":
                        async for event in agent.astream_events(None, config=config, version="v1"):
                            if event["event"] == "on_chat_model_stream" and event.get("metadata", {}).get("langgraph_node") == "agent":
                                content = event["data"]["chunk"].content
                                if content:
                                    print(content, end="", flush=True)
                    else:
                        print("❌ 거부됨")
                        rejection_msgs = [ToolMessage(tool_call_id=tc['id'], content="User rejected.") for tc in last_msg.tool_calls]
                        await agent.aupdate_state(config, {"messages": rejection_msgs}, as_node="sensitive_tools")
                        async for event in agent.astream_events(None, config=config, version="v1"):
                            if event["event"] == "on_chat_model_stream" and event.get("metadata", {}).get("langgraph_node") == "agent":
                                content = event["data"]["chunk"].content
                                if content:
                                    print(content, end="", flush=True)

                print("")

            except KeyboardInterrupt:
                print("\n\n세션 종료")
                break
            except Exception as e:
                print(f"\nError: {e}")

if __name__ == "__main__":
    asyncio.run(run_session())
