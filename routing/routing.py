import os
import asyncio
import json
from datetime import datetime
from typing import Annotated, TypedDict, Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

# 도구 및 인증 관련 임포트
from tools.calendar_tools import get_calendar_tools
from tools.discord_tools import get_discord_tools
from tools.slack_tools import get_slack_tools
from tools.wikipedia_tools import get_wikipedia_tools
from google_calendar_oauth import authenticate

load_dotenv()

# 1. 상태 정의
class AgentState(TypedDict):
    # add_messages 리듀서는 새 메시지를 기존 리스트에 추가(append)합니다.
    messages: Annotated[list[BaseMessage], add_messages]

# 2. 도구 및 모델 설정
def get_tools_setup():
    """도구 목록을 분리하여 반환합니다."""
    
    # 1. 안전한 도구 (승인 불필요)
    safe_tools = []
    safe_tools.extend(get_wikipedia_tools())
    
    # 2. 민감한 도구 (승인 필요)
    sensitive_tools = []
    sensitive_tools.extend(get_slack_tools())
    sensitive_tools.extend(get_discord_tools())
    sensitive_tools.extend(get_calendar_tools())
    
    # 3. 전체 도구 (모델 바인딩용)
    all_tools = safe_tools + sensitive_tools
    
    return safe_tools, sensitive_tools, all_tools

def get_model():
    _, _, all_tools = get_tools_setup()
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    return llm.bind_tools(all_tools)

# 3. 라우팅 로직
def custom_tool_route(state: AgentState) -> Literal["safe_tools", "sensitive_tools", "__end__"]:
    """
    도구 호출을 분석하여 안전한 도구인지 민감한 도구인지 판단하고 라우팅합니다.
    """
    messages = state["messages"]
    last_message = messages[-1]
    
    # 도구 호출이 없으면 종료 (텍스트 응답)
    if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
        return END
    
    # 호출된 도구 이름 목록 확인
    tool_calls = last_message.tool_calls
    called_tool_names = [tc["name"] for tc in tool_calls]
    
    # 민감한 도구 이름 목록
    _, sensitive_tools_objs, _ = get_tools_setup()
    sensitive_tool_names = {t.name for t in sensitive_tools_objs}
    
    # 만약 호출된 도구 중 하나라도 민감한 도구라면 -> sensitive_tools로 라우팅 (승인 절차 거침)
    if any(name in sensitive_tool_names for name in called_tool_names):
        return "sensitive_tools"
        
    # 그 외 (즉, 안전한 도구만 호출된 경우) -> safe_tools로 라우팅 (자동 실행)
    return "safe_tools"

# 4. 노드 함수 정의
async def agent_node(state: AgentState, config: RunnableConfig):
    """현재 상태(대화 기록)를 기반으로 모델을 호출하는 노드입니다."""
    current_date = datetime.now().strftime("%Y-%m-%d %A")
    
    SYSTEM_PROMPT = f"""당신은 다음과 같은 기능을 수행할 수 있는 유능한 비서입니다:
1. 사용자와 일반적인 대화 나누기
2. 슬랙(Slack) 메시지 조회
3. 디스코드(Discord) 메시지 조회
4. 구글 캘린더(Google Calendar) 일정 관리 (생성, 조회, 수정, 삭제)
5. 위키백과(Wikipedia) 지식 검색

사용자가 슬랙, 디스코드, 구글 캘린더 작업 또는 지식 검색을 요청하면 반드시 적절한 도구(tool)를 사용하세요. 
일반적인 질문이나 대화의 경우에는 도구 없이 직접 응답하면 됩니다.

**중요:** 
- 도구를 사용하여 실제로 작업을 수행하기 전에는, 항상 어떤 작업을 할 것인지 사용자에게 먼저 설명하고 확인을 받으세요.
- **예외:** 위키백과(Wikipedia) 검색은 별도의 확인 없이 바로 수행해도 됩니다. 단, 위키백과에서 정보를 가져온 경우에는 "위키백과에 따르면..." 또는 "(출처: 위키백과)" 와 같이 출처를 명시해주세요.
- 단순히 정보를 조회(Get/Read)하는 경우에도 사용자의 요청이 명확한지 확인하세요.

현재 날짜와 시간은 {current_date} 입니다. 사용자의 '오늘', '내일' 등의 요청은 이 날짜를 기준으로 처리하세요.
"""
    
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    
    llm_with_tools = get_model()
    response = await llm_with_tools.ainvoke(messages, config)
    
    return {"messages": [response]}

# 5. 그래프 생성
async def create_simple_agent():
    """LangGraph StateGraph를 사용하여 에이전트를 생성합니다."""
    
    print("🔐 Google Calendar 인증 확인 중...")
    # await authenticate() # [TEST MODE] Google Auth Temporarily Disabled

    safe_tools_list, sensitive_tools_list, all_tools = get_tools_setup()
    
    # 노드 생성
    # safe_tools 노드: 안전한 도구만 실행
    safe_tool_node = ToolNode(safe_tools_list)
    
    # sensitive_tools 노드: 모든 도구 실행 가능 (복합 호출 시 승인 후 처리 위함)
    # 민감한 경로로 들어왔다는 건 승인을 거쳤다는 뜻이므로 모든 도구 실행 권한 부여
    sensitive_tool_node = ToolNode(all_tools)

    # 그래프 빌더 초기화
    workflow = StateGraph(AgentState)

    # 노드 추가
    workflow.add_node("agent", agent_node)
    workflow.add_node("safe_tools", safe_tool_node)
    workflow.add_node("sensitive_tools", sensitive_tool_node)

    # 엣지 연결
    workflow.add_edge(START, "agent")

    # 조건부 엣지: 커스텀 라우터 사용
    workflow.add_conditional_edges(
        "agent",
        custom_tool_route,
    )

    # 도구 실행 후 다시 에이전트로 복귀
    workflow.add_edge("safe_tools", "agent")
    workflow.add_edge("sensitive_tools", "agent")

    # 체크포인터 (메모리)
    checkpointer = InMemorySaver()

    # 컴파일 (HITL 설정 포함)
    # sensitive_tools 노드 실행 직전에만 멈춥니다.
    app = workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["sensitive_tools"]
    )
    
    return app

async def run_simple_session():
    """인터랙티브 세션 실행"""
    print("=" * 60)
    print("스마트 라우팅 에이전트 (Hybrid HITL Ver.)")
    print("=" * 60)
    
    agent = await create_simple_agent()
    
    # 세션 ID 설정
    thread_id = "native_session_v2"
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in ["quit", "exit", "종료"]:
                print("비서를 종료합니다. 감사합니다!")
                break

            if not user_input:
                continue

            inputs = {"messages": [HumanMessage(content=user_input)]}
            
            # 1. 실행 및 스트리밍
            async for event in agent.astream(inputs, config=config, stream_mode="values"):
                pass 

            # 2. 실행 후 상태 확인 (중단점 확인)
            state = await agent.aget_state(config)
            
            if state.next:
                # 다음 실행할 노드가 'sensitive_tools'인 경우에만 승인 절차 진행
                next_node = state.next[0]
                if next_node == "sensitive_tools":
                    print("\n" + "🚨" + "=" * 38)
                    print("중요 작업 승인 요청")
                    print("=" * 40)
                    
                    last_message = state.values["messages"][-1]
                    tool_calls = last_message.tool_calls
                    
                    for tc in tool_calls:
                        print(f"🛠️  도구: {tc['name']}")
                        print(f"📦 인자: {json.dumps(tc['args'], indent=2, ensure_ascii=False)}")
                    
                    print("\n[a]승인(Approve), [r]거절(Reject)")
                    decision = input("선택: ").strip().lower()

                    if decision in ["a", "approve", "ㅁ", "y", "yes"]:
                        print("✅ 승인됨. 작업을 수행합니다...")
                        async for event in agent.astream(None, config=config, stream_mode="values"):
                            pass
                            
                    else:
                        print("❌ 거절됨. 작업을 취소합니다.")
                        
                        rejection_messages = []
                        for tc in tool_calls:
                            rejection_messages.append(
                                ToolMessage(
                                    tool_call_id=tc["id"],
                                    content="User rejected this tool call."
                                )
                            )
                        
                        await agent.update_state(
                            config, 
                            {"messages": rejection_messages},
                            as_node="sensitive_tools" 
                        )
                        
                        print("🔄 거절 사실을 에이전트에게 알립니다...")
                        async for event in agent.astream(None, config=config, stream_mode="values"):
                            pass

            # 최종 응답 출력
            final_state = await agent.aget_state(config)
            if final_state.values and "messages" in final_state.values:
                last_msg = final_state.values["messages"][-1]
                if last_msg.type == "ai" and last_msg.content:
                    print(f"\nAssistant: {last_msg.content}")

        except Exception as e:
            print(f"\n시스템 에러 발생: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(run_simple_session())