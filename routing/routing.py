import os
import asyncio
import json
from datetime import datetime
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

# 도구 및 인증 관련 임포트
from tools.calendar_tools import get_calendar_tools
from tools.discord_tools import get_discord_tools
from tools.slack_tools import get_slack_tools
# 이전에 만든 FastAPI 기반 인증 함수를 불러옵니다 (파일명이 google_calendar_oauth.py 가정)
from google_calendar_oauth import authenticate 

load_dotenv()

# 1. 현재 날짜 정보 동적 생성
current_date = datetime.now().strftime("%Y-%m-%d %A")

# 2. 한국어 시스템 프롬프트
SYSTEM_PROMPT = f"""당신은 다음과 같은 기능을 수행할 수 있는 유능한 비서입니다:
1. 사용자와 일반적인 대화 나누기
2. 슬랙(Slack) 메시지 조회
3. 디스코드(Discord) 메시지 조회
4. 구글 캘린더(Google Calendar) 일정 관리 (생성, 조회, 수정, 삭제)

사용자가 슬랙, 디스코드 또는 구글 캘린더와 관련된 작업을 요청하면 반드시 적절한 도구(tool)를 사용하세요. 일반적인 질문이나 대화의 경우에는 도구 없이 직접 응답하면 됩니다.

**중요:** 도구를 사용하여 실제로 작업을 수행하기 전에는, 항상 어떤 작업을 할 것인지 사용자에게 먼저 설명하고 확인을 받으세요.

현재 날짜와 시간은 {current_date} 입니다. 사용자의 '오늘', '내일' 등의 요청은 이 날짜를 기준으로 처리하세요.
"""

async def create_simple_agent():
    """FastAPI 인증 확인 후 에이전트 생성"""
    
    # [추가] 에이전트 시작 시 구글 인증 먼저 확인 (토큰 없으면 여기서 서버 실행)
    print("🔐 Google Calendar 인증 확인 중...")
    await authenticate() 

    tools = []
    tools.extend(get_slack_tools())
    tools.extend(get_discord_tools())
    tools.extend(get_calendar_tools())

    tool_names = [tool.name for tool in tools]
    print(f"✅ 로드된 도구 ({len(tools)}개): {tool_names}\n")

    interrupt_config = {
        tool_name: {"allowed_decisions": ["approve", "edit", "reject"]} for tool_name in tool_names
    }

    checkpointer = InMemorySaver()

    agent = create_agent(
        model=ChatOpenAI(model="gpt-4o", temperature=0),
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        middleware=[
            HumanInTheLoopMiddleware(
                interrupt_on=interrupt_config,
                description_prefix="도구 실행을 위해 승인이 필요합니다.",
            ),
        ],
        name="simple_routing_agent",
    )

    return agent

async def run_simple_session():
    """인터랙티브 세션 실행"""
    print("=" * 60)
    print("스마트 라우팅 에이전트 (FastAPI 인증 통합 버전)")
    print("=" * 60)
    
    # 에이전트 생성 (인증 포함)
    agent = await create_simple_agent()

    thread_id = "simple_session_final" # 새로운 세션 ID
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ["quit", "exit", "종료"]:
            print("비서를 종료합니다. 감사합니다!")
            break

        if not user_input:
            continue

        try:
            # 에이전트 호출
            response = await agent.ainvoke(
                {"messages": [{"role": "user", "content": user_input}]}, config=config
            )

            # Human-In-The-Loop 처리 (중단 발생 시)
            while response.get("__interrupt__"):
                interrupt_list = response["__interrupt__"]

                for interrupt_obj in interrupt_list:
                    print("\n" + "🚨" + "=" * 38)
                    print("사용자 승인 대기 중")
                    print("=" * 40)
                    
                    interrupt_value = interrupt_obj.value
                    tool_name = "Unknown"
                    tool_args = {}

                    if isinstance(interrupt_value, dict) and 'action_requests' in interrupt_value:
                        request = interrupt_value['action_requests'][0]
                        tool_name = request.get("name", "Unknown")
                        tool_args = request.get("args", {})

                    print(f"실행할 도구: {tool_name}")
                    print(f"입력 데이터: {json.dumps(tool_args, indent=2, ensure_ascii=False)}")
                    print("\n[a]승인(Approve), [r]거절(Reject)")

                    decision = input("선택: ").strip().lower()

                    if decision in ["a", "approve", "ㅁ"]:
                        # 수정된 결정 리스트 구조 적용
                        response = await agent.ainvoke(
                            Command(resume={"decisions": [{"type": "approve"}]}), 
                            config=config
                        )
                    elif decision in ["r", "reject", "ㄱ"]:
                        response = await agent.ainvoke(
                            Command(resume={"decisions": [{"type": "reject"}]}), 
                            config=config
                        )
                        print("\n❌ 사용자가 실행을 거절했습니다.")
                        break # 루프 탈출
                    else:
                        print("\n⚠️ 올바른 옵션을 선택해주세요.")
                        continue

            # 최종 응답 출력
            if "messages" in response and response["messages"]:
                last_message = response["messages"][-1]
                if hasattr(last_message, "content") and last_message.content:
                    print(f"\nAssistant: {last_message.content}")

        except Exception as e:
            print(f"\n시스템 에러 발생: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(run_simple_session())