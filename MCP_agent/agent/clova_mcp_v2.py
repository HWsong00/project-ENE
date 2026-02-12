"""
routing/clova_mcp_v2.py - 개선된 MCP 에이전트

기존 clova_mcp.py 대비 개선:
1. analyzer 제거 → context_builder (LLM 호출 제거)
2. search_long_term_memory 도구 제거 → 자동 검색
3. 인터페이스 기반 의존성 주입
4. 책임 분리 (Retriever, Repository, Summarizer, WindowTrimmer)

사용법:
    python routing/clova_mcp_v2.py
"""

import os
import sys
import asyncio
import uuid
import re
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from dotenv import load_dotenv

# 상위 디렉토리 추가
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# LangGraph/LangChain 임포트
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool

# MCP 클라이언트
try:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    HAS_MCP = True
except ImportError:
    print("Warning: langchain-mcp-adapters not found. MCP features disabled.")
    HAS_MCP = False

# Clova LLM
try:
    from langchain_naver import ChatClovaX
    HAS_CLOVA = True
except ImportError:
    print("Warning: langchain-naver not found.")
    HAS_CLOVA = False

from langchain_core.utils.function_calling import convert_to_openai_tool
from typing import Any

# 로컬 모듈
from memory import create_memory_system, MemoryRetriever
from nodes import ContextBuilderNode, MemoryManagerNode, ContextBuilderConfig, MemoryManagerConfig
from graph import create_graph, AgentState
from agent.persona_logic import PersonaManager


# ============================================================
# 환경 설정
# ============================================================

load_dotenv()

API_KEY = os.getenv("NCP_CLOVASTUDIO_API_KEY", "")
REQUEST_ID = os.getenv("NCP_CLOVASTUDIO_REQUEST_ID", "")
HOST = 'clovastudio.stream.ntruss.com'
SLACK_MCP_URL = os.getenv("SLACK_MCP_URL")
# MCP 서버 설정
MCP_SERVERS = {
    "naver_search": {
        "url": "http://127.0.0.1:8000/mcp/",
        "transport": "streamable_http"
    },
    "discord-mcp": {
        "url": "http://localhost:8001/mcp/",
        "transport": "streamable_http"
    },
        "playwright-mcp": {
        "url": "http://localhost:8931/mcp",
        "transport": "streamable_http",
    }
}
# Slack MCP only if URL is configured
if SLACK_MCP_URL:
    MCP_SERVERS["slack-mcp"] = {
        "url": SLACK_MCP_URL,
        "transport": "sse",
    }
# 민감한 도구 목록 (HITL 필요)
SENSITIVE_TOOL_NAMES = {
    "send_message",
    "read_messages",
    "add_reaction",
    "channels_list",
    "conversations_history",
    "conversations_add_message"
}

# ============================================================
# Tool Schema Fix for Clova
# ============================================================

def _recursive_fix_properties(schema: Any):
    """스키마 내 모든 object 타입에 properties 추가"""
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


# ============================================================
# MCP 도구 로드
# ============================================================

async def load_mcp_tools() -> tuple[List, List]:
    """
    MCP 서버에서 도구 로드

    Returns:
        (safe_tools, sensitive_tools) 튜플
    """
    if not HAS_MCP:
        return [], []

    safe_tools = []
    sensitive_tools = []

    try:
        client = MultiServerMCPClient(MCP_SERVERS)
        all_tools = await client.get_tools()

        for t in all_tools:
            name = t.name if hasattr(t, 'name') else str(t)

            if name in SENSITIVE_TOOL_NAMES:
                sensitive_tools.append(t)
            else:
                safe_tools.append(t)

        print(f"[MCP] Loaded {len(safe_tools)} safe tools, {len(sensitive_tools)} sensitive tools")

    except Exception as e:
        print(f"[MCP] Error loading tools: {e}")

    return safe_tools, sensitive_tools


# ============================================================
# 그래프 생성
# ============================================================

async def create_agent_graph(checkpointer):
    """
    Standard ReAct 에이전트 그래프 생성

    Args:
        checkpointer: AsyncSqliteSaver instance from async context manager

    Returns:
        컴파일된 StateGraph
    """
    if not HAS_CLOVA or not API_KEY:
        raise ValueError("Clova API key not configured")

    # 1. 메모리 시스템 생성
    print("[Init] Creating memory system...")
    memory_system = create_memory_system(
        api_key=API_KEY,
        request_id=REQUEST_ID,
        host=HOST,
        persist_directory="./chroma_db"
    )

    # 2. MCP 도구 로드
    print("[Init] Loading MCP tools...")
    safe_tools, sensitive_tools = await load_mcp_tools()

    # 3. LLM 생성 (단일 LLM - Standard ReAct)
    print("[Init] Creating LLM...")
    llm = ChatClovaX(
        model="HCX-005",
        temperature=0.5,  
        max_tokens=4096
    )

    all_tools = safe_tools + sensitive_tools
    print(f"[Init] Total {len(all_tools)} tools loaded")


    print("[Init] Building graph...")
    graph = create_graph(
        llm=llm,
        safe_tools=safe_tools,
        sensitive_tools=sensitive_tools,
        tool_fixer=fix_clova_tool_schema,
        retriever=memory_system["retriever"],
        repository=memory_system["repository"],
        summarizer=memory_system["summarizer"],
        window_trimmer=memory_system["window_trimmer"],
        persona_manager_cls=PersonaManager,
        checkpointer=checkpointer,
        context_config=ContextBuilderConfig(
            max_memories=5,
            similarity_threshold=0.7
        ),
        memory_config=MemoryManagerConfig(
            token_threshold=8192,
            max_tokens_after_trim=4000
        )
    )

    print("[Init] Graph ready!")
    return graph


# ============================================================
# 세션 실행
# ============================================================

async def run_session():
    """대화 세션 실행"""

    print("\n" + "=" * 60)
    print("=" * 60)
    print("\n명령어: /status, /boost, /reset, /tools, /quit\n")

    # 체크포인터를 async context manager로 생성
    async with AsyncSqliteSaver.from_conn_string("persona_mcp_v2.sqlite") as checkpointer:
        # 그래프 생성 (checkpointer 전달)
        try:
            graph = await create_agent_graph(checkpointer)
        except Exception as e:
            print(f"Error creating graph: {e}")
            return

        # 세션 설정
        config = {
            "configurable": {
                "thread_id": "mcp_session_v2"
            }
        }

        # 초기 상태
        user_profile = {
            "nickname": "",
            "relation_type": "친한 친구",
            "first_meet_date": datetime.now().isoformat()
        }

        while True:
            try:
                current = await graph.aget_state(config)
                current_vals = current.values if current.values else {}
                user_input = input("\n👤 You: ").strip()

                if not user_input:
                    continue

                # 명령어 처리
                if user_input.lower() == "/quit":
                    print("👋 안녕히 가세요!")
                    break

                if user_input.lower() == "/status":
                    print("\n📊 세션 상태:")
                    print(f"  Thread ID: mcp_session_v2")
                    print(f"  Profile: {current_vals.get('user_profile', user_profile)}")
                    print(f" Intimacy Level: {current_vals.get('intimacy_level', 50)}")
                    continue
                
                if user_input.lower() == "/boost":
                    level = current_vals.get("intimacy_level", 50)

                    await graph.aupdate_state(config , {"intimacy_level": min(100, level + 10)})
                    print(f"친밀도 증가: {level} → {min(100, level + 10)}")
                    continue

                if user_input == "/reset":
                    # 새 thread_id 생성으로 완전한 초기화
                    new_thread_id = f"mcp_session_v2_{uuid.uuid4().hex[:8]}"
                    config["configurable"]["thread_id"] = new_thread_id
                    user_profile = {"nickname": "", "relation_type": "AI 비서"}
                    print(f"전체 초기화 완료 (새 세션: {new_thread_id})")
                    continue

                if user_input == "/tools":
                    safe_tools, sensitive_tools = await load_mcp_tools()
                    print(f"[Safe Tools]: {[t.name for t in safe_tools]}")
                    print(f"[Sensitive Tools]: {[t.name for t in sensitive_tools]}")
                    continue
                
                current = await graph.aget_state(config)
                current_vals = current.values if current.values else {}
                # 상태 준비
                state = {
                    "messages": [HumanMessage(content=user_input)],
                    "user_id": "default",
                    "intimacy_level": current_vals.get("intimacy_level", 50), # 기본값 50,
                    "user_profile": current_vals.get("user_profile", user_profile),
                    "system_prompt": "",
                    "retrieved_memories": [],
                    "context_metadata": {}
                }

                # 그래프 실행
                print("\n🤖 AI: ", end="", flush=True)

                result = await graph.ainvoke(state, config)

                # 응답에서 호감도 변화 및 닉네임 파싱 후 업데이트
                if result.get("messages"):
                    for msg in reversed(result["messages"]):
                        if isinstance(msg, AIMessage) and msg.content:
                            # JSON 형식 응답 파싱 시도
                            try:
                                # JSON 블록 추출 시도
                                json_match = re.search(r'\{[^{}]*"답변"[^{}]*\}', msg.content)
                                if json_match:
                                    response_data = json.loads(json_match.group())

                                    # 1. 호감도 변화 처리
                                    affinity_change = response_data.get("호감도변화", 0)
                                    if affinity_change:
                                        current_intimacy = current_vals.get("intimacy_level", 50)
                                        new_intimacy = max(0, min(100, current_intimacy + affinity_change))
                                        await graph.aupdate_state(config, {"intimacy_level": new_intimacy})
                                        print(f"  💕 친밀도: {current_intimacy} → {new_intimacy}")

                                    # 2. 닉네임 변화 처리
                                    new_nickname = response_data.get("nickname", "")
                                    current_profile = current_vals.get("user_profile", user_profile)
                                    if new_nickname and new_nickname != current_profile.get("nickname", ""):
                                        updated_profile = {**current_profile, "nickname": new_nickname}
                                        await graph.aupdate_state(config, {"user_profile": updated_profile})
                                        print(f"  📛 닉네임 설정: '{new_nickname}'")

                                    # 3. 관계 타입 변화 처리
                                    new_relation = response_data.get("relation", "")
                                    if new_relation and new_relation != current_profile.get("relation_type", ""):
                                        updated_profile = current_vals.get("user_profile", user_profile)
                                        updated_profile = {**updated_profile, "relation_type": new_relation}
                                        await graph.aupdate_state(config, {"user_profile": updated_profile})
                                        print(f"  🤝 관계 타입: '{new_relation}'")

                                    new_emotion = response_data.get("감정", "")
                                    if new_emotion:
                                        await graph.aupdate_state(config,{"current_emotion": new_emotion})
                                        print(f"  😊 감정: '{new_emotion}'")

                                    # 답변 내용만 출력
                                    answer = response_data.get("답변", msg.content)
                                    print(answer)
                                else:
                                    # JSON 형식이 아니면 그냥 출력
                                    print(msg.content)
                            except (json.JSONDecodeError, Exception):
                                print(msg.content)
                            break

                # 메타데이터 출력 (디버그)
                metadata = result.get("context_metadata", {})
                if metadata.get("memories_found", 0) > 0:
                    print(f"\n  💭 {metadata['memories_found']}개의 관련 기억 활용됨")

            except KeyboardInterrupt:
                print("\n\n👋 안녕히 가세요!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                import traceback
                traceback.print_exc()


# ============================================================
# 메인
# ============================================================

if __name__ == "__main__":
    asyncio.run(run_session())
