
import os
import sys
import asyncio
import json
from datetime import datetime
from typing import Annotated, TypedDict, Any, Optional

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
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

# MCP Client
from langchain_mcp_adapters.client import MultiServerMCPClient

# Persona Logic
from persona_logic_base import PersonaManager

# Executors from root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.langchain_rag_executor import LangChainRAGExecutor
from utils.sliding_window_executor import SlidingWindowExecutor
from utils.summary_executor import SummarizationExecutor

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
    "google-calendar-mcp": {
        "url": "http://localhost:8002/mcp/",
        "transport": "streamable_http",
    },
}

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
    # Google Calendar
    "list_calendar_events",
    "create_calendar_event",
    "update_calendar_event",
    "delete_calendar_event",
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

    analysis_prompt = """당신은 감정을 가진 에이전트입니다. 사용자의 대화 태도에 따라 당신이 느끼는 친밀감의 변화를 분석하세요. 출력에 이모지는 금지합니다.
    
    [분석 기준]
    - 사용자가 예의 바르고 다정한가? (+점수)
    - 사용자가 무례하거나 당신을 도구로만 취급하는가? (-점수)
    - 대화의 깊이가 깊어지고 서로를 알아가는 과정인가? (+점수)
    - 한 번의 분석에서 최대 변화 폭은 2 이내로 제한.



    [결과 항목]
    1. mood: 현재 당신(AI)이 사용자에게 느끼는 주관적 감정 (예: 고마움, 당황함, 친근함, 거리감 느껴짐)
    2. intimacy_change: 당신의 호감도 변화량 (-5 ~ +5)
    3. reason: 왜 그런 감정을 느끼게 되었는지 당신의 입장에서 서술
    4. new_nickname: 사용자가 제안한 호칭이 있다면 반영 (없으면 null)
    5. new_relation: 당신이 생각하는 사용자와의 관계 설정이 바뀌었다면(입력 예시. 친구할래?, 너를 자식처럼 생각할게., 등) 그 관계(관계 예시. 친구, 부모와 자식), 아니면 null.
    
    출력 형식(JSON):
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
        "maxTokens": 2500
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

def get_persona_prompt(current_date: str, pm: PersonaManager, ai_mood: str, context: str = "") -> str:
    """MCP 도구에 맞춘 페르소나 프롬프트 생성"""
    context_instruction = ""
    if context:
        context_instruction = f"""
**[기억/문맥 정보]**
다음은 과거 대화 내용이나 저장된 정보입니다. 답변에 참고하세요:
{context}
"""
    return f"""당신은 사용자의 '{pm.relation_type}' 페르소나를 맡은 AI 에이전트입니다.
현재 당신은 사용자에게 '{ai_mood}'라는 감정을 느끼고 있으며, 친밀도는 100점 만점에 {pm.affinity}점입니다.

[말투 및 제약 사항]
1. {pm._get_speech_guideline()}
2. 현재 당신의 기분({ai_mood})을 **텍스트 표현으로만** 말투에 녹여내세요.
3. 모든 답변은 '{pm.relation_type}'의 페르소나를 유지해야 합니다.
4. 감정 표현은 단어 선택과 문장 구조로만 표현하세요.

[기능 및 도구 - MCP 서버]
1. **웹 검색** (web_search): 네이버 검색 API로 정보 검색
2. **웹 브라우징** (browser_navigate): 웹 페이지 내용 가져오기
3. **디스코드** (send_message, read_messages, add_reaction): 메시지 전송/조회/리액션
4. **슬랙** (channels_list, conversations_history 등): 채널 목록, 메시지 조회
5. **구글 캘린더** (list_calendar_events, create_calendar_event, update_calendar_event, delete_calendar_event): 일정 관리
6. **장기 기억** (search_long_term_memory): 과거 대화 검색

### [도구 사용 필수 규칙]
1. 행동 우선: 요청 시 서술보다 Tool 호출이 최우선입니다. Tool을 호출하지않고 호출했다고 하지 마십시오.
2. 복수 처리: 대상 개수만큼 Tool을 개별 호출하세요.
3. 검색 루틴: 위키/장기기억은 설명 없이 즉시 호출하세요.
4. 과거 기억에 대한 시기를 물어본다면 장기기억을 먼저 호출하라.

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
# System Prompt Generator for create_agent
# =============================================================================

def get_system_prompt_for_state(state: AgentState) -> str:
    """AgentState로부터 시스템 프롬프트 생성"""
    current_date = datetime.now().strftime("%Y-%m-%d %A")
    level = state.get("intimacy_level", 0)
    mood = state.get("user_mood", "Normal")

    pm = PersonaManager(
        nickname=state.get("nickname", "사용자"),
        relation_type=state.get("relation_type", "AI 비서"),
        affinity=level,
        first_meet_date=state.get("first_meet_date")
    )

    return get_persona_prompt(current_date, pm, mood)

# =============================================================================
# Graph Construction using create_agent
# =============================================================================

def create_agent_with_persistence(memory):
    """
    create_agent를 활용한 LangGraph 에이전트 그래프 생성

    기존 흐름 유지하면서 create_agent 통합:
    1. analyzer: 사용자 감정/호감도 분석
    2. agent: create_agent로 생성 (모든 도구 포함)
    3. tools: 도구 실행 노드 (safe는 자동, sensitive는 HITL)
    4. memory_manager: 메모리 관리
    """
    from langgraph.prebuilt import ToolNode

    safe_tools_list, sensitive_tools_list, all_tools = get_tools_setup()

    # ChatClovaX 모델 생성
    llm = ChatClovaX(model="HCX-005", temperature=0.1, max_tokens=2048)

    # create_agent로 전체 에이전트 생성 (모든 도구 포함)
    # 하지만 state_schema 문제로 기존 방식 유지

    # Agent 노드 - 모든 도구를 알고 있음
    async def agent_node(state: AgentState, config: RunnableConfig):
        """메인 에이전트 노드 (모든 도구 인식)"""
        # system_prompt = get_system_prompt_for_state(state)
        # messages = [SystemMessage(content=system_prompt)] + state["messages"]

        # # 모든 도구를 바인딩
        # llm_with_tools = llm.bind_tools(fix_clova_tool_schema(all_tools))
        # response = await llm_with_tools.ainvoke(messages, config)

        # return {"messages": [response]}

        rel = state.get("relation_type", "AI 비서")
        mood = state.get("user_mood", "평온")
        
        system_prompt = get_system_prompt_for_state(state)
        
        # 더 강력한 이모지 금지 지시
        if any(isinstance(m, ToolMessage) for m in state["messages"]):
            instruction = f"\n\n[데이터 보고 지침 - 필수]\n지금 들어온 도구 결과를 '{rel}'의 말투로 설명하세요.\n**절대 규칙: 이모지/이모티콘 사용 금지. 텍스트로만 작성.**"
        else:
            instruction = "\n\n[응답 형식 - 필수]\n**절대 규칙: 이모지/이모티콘 사용 금지. 순수 텍스트로만 답변.**"

        full_prompt = system_prompt + instruction
        messages = [SystemMessage(content=full_prompt)] + state["messages"]
        
        # 도구 바인딩 및 실행
        llm_with_tools = llm.bind_tools(fix_clova_tool_schema(all_tools))
        response = await llm_with_tools.ainvoke(messages, config)
        
        return {"messages": [response]}




    # Safe tools 노드
    safe_tool_node = ToolNode(safe_tools_list)

    # Sensitive tools 노드 - 로깅 추가를 위한 커스텀 래퍼
    async def sensitive_tool_node(state: AgentState, config: RunnableConfig):
        """Sensitive tools 실행 with 로깅"""
        messages = state["messages"]
        last_message = messages[-1]

        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return {}

        print(f"\n🔧 도구 실행 시작: {len(last_message.tool_calls)}개")
        for tc in last_message.tool_calls:
            print(f"   - {tc['name']}({tc['args']})")

        try:
            # ToolNode로 실제 실행
            tool_executor = ToolNode(all_tools)
            result = await tool_executor.ainvoke(state, config)

            print(f"도구 실행 완료")

            return result

        except Exception as e:
            print(f"❌ 도구 실행 에러: {e}")
            import traceback
            traceback.print_exc()
            # 에러 메시지를 ToolMessage로 반환
            error_msgs = [
                ToolMessage(
                    tool_call_id=tc['id'],
                    content=f"Error executing {tc['name']}: {str(e)}"
                )
                for tc in last_message.tool_calls
            ]
            return {"messages": error_msgs}

    # Agent 후 라우팅
    def route_after_agent(state: AgentState) -> str:
        """agent 응답 후 도구 실행 여부 및 타입 확인"""
        messages = state["messages"]
        if not messages:
            return "memory_manager"

        last_message = messages[-1]

        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            tool_calls = last_message.tool_calls
            called_tool_names = [tc["name"] for tc in tool_calls]

            # Sensitive tool이 하나라도 있으면 sensitive_tools로
            if any(name in SENSITIVE_TOOL_NAMES for name in called_tool_names):
                return "sensitive_tools"

            # 모두 safe tools면 safe_tools로
            return "safe_tools"

        # 도구 호출 없으면 메모리 관리로
        return "memory_manager"

    # 메인 워크플로우 구성
    workflow = StateGraph(AgentState)

    workflow.add_node("analyzer", analyze_interaction_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("safe_tools", safe_tool_node)
    workflow.add_node("sensitive_tools", sensitive_tool_node)
    workflow.add_node("memory_manager", memory_management_node)

    workflow.add_edge(START, "analyzer")
    workflow.add_edge("analyzer", "agent")

    workflow.add_conditional_edges("agent", route_after_agent)

    # 도구 실행 후 agent로 돌아가서 추가 작업 확인
    workflow.add_edge("safe_tools", "agent")
    workflow.add_edge("sensitive_tools", "agent")
    workflow.add_edge("memory_manager", END)

    app = workflow.compile(checkpointer=memory)
    return app

# =============================================================================
# Session Runner
# =============================================================================

async def execute_graph_with_hitl(agent, inputs, config):
    """
    그래프를 실행하면서 HITL(Human-in-the-Loop) 처리를 수행.
    Sensitive tools 실행 전 사용자 승인을 요청하고,
    그래프가 완전히 완료될 때까지 반복 실행.

    Args:
        agent: LangGraph 에이전트
        inputs: 초기 입력 (첫 실행 시) 또는 None (재실행 시)
        config: 그래프 설정 (thread_id 등)

    Returns:
        bool: 정상 완료 시 True
    """
    current_inputs = inputs

    while True:
        should_break_execution = False

        async for chunk in agent.astream(current_inputs, config=config, stream_mode="updates"):
            for node_name, output in chunk.items():
                if node_name == "agent":
                    # Agent 응답 출력
                    if "messages" in output and output["messages"]:
                        last_msg = output["messages"][-1]
                        if hasattr(last_msg, "content") and isinstance(last_msg.content, str):
                            print(last_msg.content, end="", flush=True)

                    # Agent가 도구 호출을 생성했는지 확인
                    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                        # Sensitive tools인지 확인
                        tool_names = [tc["name"] for tc in last_msg.tool_calls]
                        if any(name in SENSITIVE_TOOL_NAMES for name in tool_names):
                            # Sensitive tools 실행 전 승인 요청
                            print("\n\n🚨 민감한 도구 실행 승인 요청")
                            for tc in last_msg.tool_calls:
                                print(f"🛠️  {tc['name']} args={tc['args']}")

                            approval = input("승인? (y/n): ").strip().lower()

                            if approval != "y":
                                print("❌ 거부됨")
                                # 거부 시 명확한 메시지를 상태에 추가
                                rejection_msgs = [
                                    ToolMessage(
                                        tool_call_id=tc['id'],
                                        content="사용자가 이 작업을 거부했습니다. 다시 시도하지 말고, 거부 사실을 사용자에게 정중하게 알려주세요."
                                    )
                                    for tc in last_msg.tool_calls
                                ]
                                # 거부 메시지를 상태에 추가하여 agent가 응답할 수 있도록 함
                                await agent.aupdate_state(
                                    config,
                                    {"messages": rejection_msgs},
                                    as_node="sensitive_tools"
                                )
                                should_break_execution = True
                                break
                            else:
                                print("✅ 승인됨. 도구 실행 중...")

                elif node_name in ["safe_tools", "sensitive_tools", "analyzer", "memory_manager"]:
                    pass  # 조용히 실행

            if should_break_execution:
                break

        # 현재 상태 확인
        current_state = await agent.aget_state(config)

        # 다음 노드가 없으면 완료
        if not current_state.next:
            return True

        # 다음 반복을 위해 inputs를 None으로 설정 (상태에서 계속 진행)
        current_inputs = None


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
                if user_input.lower() in ['exit', 'quit','종료', '나가기']: 
                    print("\n[System] 프로그램을 종료합니다. 대화 내용을 요약하는 중...")
                    all_messages = current_state.values.get("messages", [])
                    if all_messages and summarization_executor:
                        # 요약할 텍스트 추출 (Human과 AI 메시지만)
                        text_to_summarize = "\n".join([
                            f"{'사용자' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
                            for m in all_messages 
                            if isinstance(m, (HumanMessage, AIMessage)) and m.content
                        ])
                    if text_to_summarize.strip():
                        # 3. 요약 실행 (SummarizationExecutor 활용)
                        summary_request = {
                            "texts": [text_to_summarize],
                            "autoSentenceSplitter": True,
                            "segCount": -1,
                            "segMaxSize": 1000,
                            "segMinSize": 300,
                            "includeAiFilters": False
                        }
                        try:
                            summary_text = summarization_executor.execute(summary_request)
                            
                            # 4. 결과 출력 및 저장
                            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            print("\n" + "="*20 + " 오늘의 대화 요약 " + "="*20)
                            print(f"일시: {timestamp}")
                            print(f"\n{summary_text}")
                            print("="*55 + "\n")

                            # 5. [선택] 요약본을 장기 기억(RAG)에 저장하여 다음 세션에서 활용
                            if rag_executor:
                                archive_data = f"[{timestamp} 최종 종료 요약]:\n{summary_text}"
                                rag_executor.add_documents_from_text([archive_data])
                                print("[System] 최종 요약본이 장기 기억 메모리에 저장되었습니다.")
                                break
                        except Exception as e:
                            print(f"[System] 요약 중 오류가 발생했습니다: {e}")
                            break
                    else:
                        print("[System] 요약할 대화 내용이 없습니다.")
                        break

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

                estimated_input_tokens = int(len(user_input) / 1.5)

                # 1000 토큰 초과 시 요약
                if estimated_input_tokens > 1000:
                    print(f"[입력 길이: ~{estimated_input_tokens} 토큰] 요약 중...")

                    if summarization_executor:
                        try:
                            summary_request = {
                                "texts": [user_input],
                                "autoSentenceSplitter": True,
                                "segCount": -1,
                                "segMaxSize": 1000,  
                                "segMinSize": 100,
                                "includeAiFilters": False
                            }

                            summarized_input = summarization_executor.execute(summary_request)

                            if summarized_input and summarized_input != 'Error':
                                print(f"✅ 요약 완료 (원본: ~{estimated_input_tokens} 토큰 → 요약: ~{int(len(summarized_input) / 1.5)} 토큰)")
                                user_input = summarized_input
                            else:
                                print("⚠️  요약 실패, 원본 사용")
                        except Exception as e:
                            print(f"⚠️  요약 에러: {e}, 원본 사용")
                    else:
                        print("⚠️  요약 기능 비활성화됨, 원본 사용")

                inputs = {"messages": [HumanMessage(content=user_input)]}

                print(f"[Level {current_state.values.get('intimacy_level', 0)}] AI: ", end="", flush=True)

                # 그래프 실행 (HITL 포함)
                await execute_graph_with_hitl(agent, inputs, config)

                print("")

            except KeyboardInterrupt:
                print("\n\n세션 종료")
                break
            except Exception as e:
                print(f"\nError: {e}")

if __name__ == "__main__":
    asyncio.run(run_session())
