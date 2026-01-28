import os
import asyncio
import json
from datetime import datetime
from typing import Annotated, TypedDict, Literal, Any, Optional

from dotenv import load_dotenv

# [CHANGED] Switch from OpenAI to Naver HyperClova X
from langchain_naver import ChatClovaX
from langchain_core.utils.function_calling import convert_to_openai_tool 

from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage, ToolMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# [CHANGED] Persistent Memory (SQLite)
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

# [NEW] Persona Logic
from persona_logic import PersonaManager

# Existing tools import
from tools.calendar_tools import get_calendar_tools
from tools.discord_tools import get_discord_tools
from tools.slack_tools import get_slack_tools
from tools.wikipedia_tools import get_wikipedia_tools

load_dotenv()

# 1. State Definition
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    intimacy_level: int 
    user_mood: Optional[str]
    last_analysis: Optional[str]
    # [NEW] Persona State
    nickname: Optional[str]
    relation_type: Optional[str]
    first_meet_date: Optional[str]

# 2. Intimacy & Mood Analyzer Node (Unchanged)
async def analyze_interaction_node(state: AgentState, config: RunnableConfig):
    messages = state["messages"]
    if not messages or not isinstance(messages[-1], HumanMessage):
        return {}

    last_user_message = messages[-1].content
    
    # Enhanced analysis prompt
    analysis_prompt = """당신은 심리 분석가입니다. 사용자의 메시지를 분석하여 JSON으로 응답하세요.
    
    [분석 항목]
    1. mood: 사용자의 현재 감정 (예: 피곤함, 신남, 우울함, 평온함, 분노)
    2. intimacy_change: 호감도 변화 점수 (-5 ~ +5)
    3. reason: 변화 이유
    4. new_nickname: (선택) 사용자가 자신을 부르는 호칭을 바꾸라고 했다면 그 호칭, 아니면 null.
    5. new_relation: (선택) 관계 설정(예: 누나, 형, 야)이 바뀌었다면 그 관계, 아니면 null.
    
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

# 3. The Logic Agent (Simplified Prompt)
def get_logic_prompt(current_date: str) -> str:
    """
    A pure, functional prompt. No persona, no emotion.
    Just focus on using tools and providing correct information.
    """
    return f"""당신은 다음과 같은 기능을 수행할 수 있는 유능한 AI 에이전트입니다:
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

**규칙:**
- 답변은 간결하고 명확한 '정보 전달' 위주로 작성하십시오.
- 감정을 섞지 말고, 사실(Fact)만 말하십시오. (페르소나와 감정은 이후 단계에서 입혀집니다.)
"""

# 4. The Style Transfer Node (The "Writer")
async def style_transfer_node(state: AgentState, config: RunnableConfig):
    """
    Takes the dry, logical response from the Agent and rewrites it 
    to match the current Intimacy Level and Mood.
    """
    messages = state["messages"]
    last_message = messages[-1]
    
    # Only rewrite AIMessages that have content (not tool calls)
    if not isinstance(last_message, AIMessage) or not last_message.content:
        return {}

    original_text = last_message.content
    level = state.get("intimacy_level", 0)
    mood = state.get("user_mood", "Normal")

    # Instantiate PersonaManager with current state
    pm = PersonaManager(
        nickname=state.get("nickname", "사용자"),
        relation_type=state.get("relation_type", "AI 비서"),
        affinity=level,
        first_meet_date=state.get("first_meet_date")
    )

    prompt = f"""당신은 '대사 수정 작가(Script Doctor)'입니다.
아래의 [원본 AI 답변]은 내용은 정확하지만 너무 딱딱합니다.
이것을 **[타겟 페르소나]**와 **[사용자 기분]**에 맞춰 **재작성(Rewrite)** 해주세요.

**[원본 AI 답변]**
{original_text}

{pm.get_style_prompt(mood)}

**[지침]**
- 원본의 정보(날짜, 시간, 데이터)는 절대 왜곡하지 마세요.
- 오직 말투와 어조, 감정 표현만 바꾸세요.
- 따옴표 없이 수정된 문장만 출력하세요.
"""

    llm = ChatClovaX(model="HCX-005", temperature=0.3, max_tokens=1024)
    response = await llm.ainvoke([HumanMessage(content=prompt)], config)
    
    # Return the NEW message, effectively replacing the old one in the stream
    return {
        "messages": [AIMessage(content=response.content, id=last_message.id)]
    }


# 5. Standard Tool Setup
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
    fixed_tools = []
    for tool in tools:
        try:
            schema = convert_to_openai_tool(tool)
        except Exception: continue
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

def get_tools_setup():
    safe_tools = get_wikipedia_tools()
    sensitive_tools = get_slack_tools() + get_discord_tools() + get_calendar_tools()
    all_tools = safe_tools + sensitive_tools
    return safe_tools, sensitive_tools, all_tools

def get_model():
    _, _, all_tools = get_tools_setup()
    sanitized_tools = fix_clova_tool_schema(all_tools)
    llm = ChatClovaX(model="HCX-005", temperature=0.1, max_tokens=2048)
    return llm.bind_tools(sanitized_tools)

# 6. Routing
def route_after_agent(state: AgentState) -> Literal["safe_tools", "sensitive_tools", "style_transfer", "__end__"]:
    messages = state["messages"]
    last_message = messages[-1]
    
    # If tools called, go to tools
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        tool_calls = last_message.tool_calls
        called_tool_names = [tc["name"] for tc in tool_calls]
        _, sensitive_tools_objs, _ = get_tools_setup()
        sensitive_tool_names = {t.name for t in sensitive_tools_objs}
        
        if any(name in sensitive_tool_names for name in called_tool_names):
            return "sensitive_tools"
        return "safe_tools"
    
    # If simple text response, go to Style Transfer
    return "style_transfer"

# 7. Main Agent Node (Logic Only)
async def agent_node(state: AgentState, config: RunnableConfig):
    current_date = datetime.now().strftime("%Y-%m-%d %A")
    system_content = get_logic_prompt(current_date)
    
    messages = [SystemMessage(content=system_content)] + state["messages"]
    llm_with_tools = get_model()
    response = await llm_with_tools.ainvoke(messages, config)
    
    return {"messages": [response]}

# 8. Graph Construction
def create_agent_with_persistence(memory):
    safe_tools_list, _, all_tools = get_tools_setup()
    
    safe_tool_node = ToolNode(safe_tools_list)
    sensitive_tool_node = ToolNode(all_tools)

    workflow = StateGraph(AgentState)

    workflow.add_node("analyzer", analyze_interaction_node)
    workflow.add_node("agent", agent_node)
    workflow.add_node("safe_tools", safe_tool_node)
    workflow.add_node("sensitive_tools", sensitive_tool_node)
    workflow.add_node("style_transfer", style_transfer_node) # NEW NODE

    # Flow
    workflow.add_edge(START, "analyzer")
    workflow.add_edge("analyzer", "agent")
    
    # Routing from Agent: To Tools OR Style Transfer
    workflow.add_conditional_edges("agent", route_after_agent)
    
    # Tools go back to Agent
    workflow.add_edge("safe_tools", "agent")
    workflow.add_edge("sensitive_tools", "agent")
    
    # Style Transfer ends the turn
    workflow.add_edge("style_transfer", END)

    app = workflow.compile(
        checkpointer=memory,
        interrupt_before=["sensitive_tools"]
    )
    return app

# 9. Running the Session
async def run_session():
    print("=" * 60)
    print("HyperClova X: Two-Stage (Logic -> Style) Agent")
    print("=" * 60)
    
    async with AsyncSqliteSaver.from_conn_string("persona_memory_v3.sqlite") as memory:
        agent = create_agent_with_persistence(memory)
        thread_id = "user_interaction_v3"
        config = {"configurable": {"thread_id": thread_id}}

        current_state = await agent.aget_state(config)
        if not current_state.values:
            await agent.aupdate_state(config, {
                "intimacy_level": 0,
                "nickname": "사용자",
                "relation_type": "AI 비서",
                "first_meet_date": datetime.now().isoformat()
            })
            print("🆕 Init (Level: 0)")
        else:
            # Ensure new fields exist for legacy sessions
            updates = {}
            if "nickname" not in current_state.values: updates["nickname"] = "사용자"
            if "relation_type" not in current_state.values: updates["relation_type"] = "AI 비서"
            if "first_meet_date" not in current_state.values: updates["first_meet_date"] = datetime.now().isoformat()
            
            if updates:
                await agent.aupdate_state(config, updates)

            lvl = current_state.values.get("intimacy_level", 0)
            nick = current_state.values.get("nickname", "사용자")
            print(f"👋 Return (Level: {lvl}, Nick: {nick})")

        while True:
            try:
                user_input = input("\nYou: ").strip()
                if user_input.lower() in ["quit", "exit"]: break
                
                # Commands
                if user_input == "/status":
                    st = await agent.aget_state(config)
                    vals = st.values
                    print(f"[STATUS] Level: {vals.get('intimacy_level')} | Mood: {vals.get('user_mood')}")
                    print(f"[PERSONA] Calling you: {vals.get('nickname')} | Relation: {vals.get('relation_type')}")
                    continue
                if user_input == "/boost":
                    curr = (await agent.aget_state(config)).values.get("intimacy_level", 0)
                    await agent.aupdate_state(config, {"intimacy_level": min(100, curr + 10)})
                    print(f"Boosted to {min(100, curr + 10)}")
                    continue
                if user_input == "/reset":
                    await agent.aupdate_state(config, {
                        "intimacy_level": 0,
                        "nickname": "사용자",
                        "relation_type": "AI 비서",
                        "first_meet_date": datetime.now().isoformat()
                    })
                    print("Reset to 0")
                    continue

                if not user_input: continue

                inputs = {"messages": [HumanMessage(content=user_input)]}
                
                # Run Graph
                # stream_mode="values" will yield the state after every node.
                # We need to filter output to show only the FINAL styled message.
                async for event in agent.astream(inputs, config=config, stream_mode="values"):
                    pass # We will pull the final state manually to avoid duplicate printing

                # Tool Approval
                state = await agent.aget_state(config)
                if state.next and state.next[0] == "sensitive_tools":
                    print("\n" + "🚨 Approval Request")
                    last_msg = state.values["messages"][-1]
                    for tc in last_msg.tool_calls:
                        print(f"🛠️  {tc['name']} args={tc['args']}")
                    
                    if input("Approve? (y/n): ").lower() == "y":
                        async for event in agent.astream(None, config=config, stream_mode="values"): pass
                    else:
                        print("❌ Rejected")
                        rejection_msgs = [ToolMessage(tool_call_id=tc['id'], content="User rejected.") for tc in last_msg.tool_calls]
                        await agent.aupdate_state(config, {"messages": rejection_msgs}, as_node="sensitive_tools")
                        async for event in agent.astream(None, config=config, stream_mode="values"): pass

                # Final Response (This will be the Styled one)
                final_state = await agent.aget_state(config)
                if final_state.values and "messages" in final_state.values:
                    last_msg = final_state.values["messages"][-1]
                    lvl = final_state.values.get("intimacy_level", 0)
                    if last_msg.type == "ai":
                        print(f"[Level {lvl}] AI: {last_msg.content}")

            except Exception as e:
                print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(run_session())