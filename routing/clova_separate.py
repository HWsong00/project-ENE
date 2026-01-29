import os
import sys
import asyncio
import json
from datetime import datetime
from typing import Annotated, TypedDict, Literal, Any, Optional, List

from dotenv import load_dotenv

# [CHANGED] Switch from OpenAI to Naver HyperClova X
from langchain_naver import ChatClovaX
from langchain_core.utils.function_calling import convert_to_openai_tool 

from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage, ToolMessage, AIMessage, RemoveMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# [CHANGED] Persistent Memory (SQLite)
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

# [NEW] Persona Logic
from persona_logic import PersonaManager

# [NEW] Import Executors from root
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

# Existing tools import
from tools.calendar_tools import get_calendar_tools
from tools.discord_tools import get_discord_tools
from tools.slack_tools import get_slack_tools
from tools.wikipedia_tools import get_wikipedia_tools

load_dotenv()

# Initialize Global Executors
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

# --- NEW TOOL FOR CONDITIONAL RETRIEVAL ---
@tool
def search_long_term_memory(query: str) -> str:
    """
    Search for information in the long-term memory (past conversations, summaries).
    Use this tool when the user asks about something discussed in the past or when you need context not present in the current conversation.
    
    Args:
        query: The search query to find relevant information.
    """
    if not rag_executor:
        return "Memory system is not active."
    
    print(f"🔍 Searching Memory for: {query}")
    # Use the vector store directly to get chunks
    docs = rag_executor.vectorstore.similarity_search(query, k=3)
    if not docs:
        return "No relevant information found in long-term memory."
    
    result = "\n\n".join([f"[Memory]: {doc.page_content}" for doc in docs])
    return result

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

# 3. The Logic Agent (Updated Prompt for Tool Usage)
def get_logic_prompt(current_date: str) -> str:
    """
    A pure, functional prompt. No persona, no emotion.
    """
    return f"""당신은 다음과 같은 기능을 수행할 수 있는 유능한 AI 에이전트입니다:
1. 사용자와 일반적인 대화 나누기
2. 슬랙(Slack) 메시지 조회
3. 디스코드(Discord) 메시지 조회
4. 구글 캘린더(Google Calendar) 일정 관리 (생성, 조회, 수정, 삭제)
5. 위키백과(Wikipedia) 지식 검색
6. **장기 기억(Memory) 검색**: 사용자의 과거 정보나 이전 대화 내용이 기억나지 않을 때 사용합니다.

사용자가 작업을 요청하거나 과거 내용을 물어보면 반드시 적절한 도구(tool)를 사용하세요. 
일반적인 질문이나 대화의 경우에는 도구 없이 직접 응답하면 됩니다.

**중요:** 
- 사용자가 정보 검색이나 작업을 요청하면 **반드시 해당 도구(Function Call)를 호출**해야 합니다. 말로만 하겠다고 하고 도구를 호출하지 않으면 안 됩니다.
- 도구를 사용하여 실제로 작업을 수행하기 전에는, 항상 어떤 작업을 할 것인지 사용자에게 먼저 설명하고 확인을 받으세요.
- **예외:** 위키백과(Wikipedia) 검색과 **장기 기억 검색**은 사용자에게 설명하지 말고, **즉시 도구를 호출**하세요. (결과가 나오면 그때 답변하세요).
- 단순히 정보를 조회(Get/Read)하는 경우에도 사용자의 요청이 명확한지 확인하세요.

**[도구 사용 예시]**
사용자: "위키백과에서 인공지능 찾아줘"
AI: (wikipedia_search 도구 호출, args={{"query": "인공지능"}})

현재 날짜와 시간은 {current_date} 입니다.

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

# --- NEW MEMORY MANAGEMENT NODE ---
async def memory_management_node(state: AgentState, config: RunnableConfig):
    """
    Checks conversation length. If too long, invokes SlidingWindowExecutor
    to prune messages, summarizes the removed ones, and archives them to RAG.
    """
    messages = state["messages"]
    
    # 1. Rapid Token Estimation (Heuristic)
    # HyperCLOVA X tokens are roughly 1 token ~ 1.5 - 2 characters for Korean/mixed text.
    # We'll use a conservative divisor of 1.5.
    total_chars = sum(len(str(m.content)) for m in messages if isinstance(m.content, str))
    estimated_tokens = int(total_chars / 1.5)
    
    # Threshold: Trigger pruning if we exceed ~2000 estimated tokens.
    # (Assuming a safe buffer before the model's actual max context)
    if estimated_tokens < 2000: 
        return {}
        
    if not sliding_window_executor or not summarization_executor or not rag_executor:
        return {}

    print(f"\n[Memory] Context approaching limit (~{estimated_tokens} tokens). Triggering Sliding Window...")

    # 2. Prepare Data for Sliding Window
    # Convert LangChain messages to dict format expected by Clova API
    formatted_messages = []
    for m in messages:
        role = "user"
        if isinstance(m, AIMessage): role = "assistant"
        elif isinstance(m, SystemMessage): role = "system"
        elif isinstance(m, ToolMessage): continue # Skip tool messages for sliding window context? Or keep them? Usually pure text is better.
        
        formatted_messages.append({"role": role, "content": str(m.content)})

    # Add a dummy system prompt if not present, as required by executor
    if formatted_messages and formatted_messages[0]['role'] != 'system':
        formatted_messages.insert(0, {"role": "system", "content": "System Context"})

    request_data = {
        "modelName": "HCX-003",
        "messages": formatted_messages,
        "maxTokens": 1000 # Reserve tokens
    }

    try:
        # 3. Execute Sliding Window
        adjusted_messages = sliding_window_executor.execute(request_data)
        if adjusted_messages == 'Error':
            return {}

        # 4. Detect Removed Messages
        # This is a heuristic matching. We compare the TAIL of the original list with the adjusted list.
        # Ideally, we should match by content.
        
        # Filter out system messages from comparison
        current_msgs_content = [m.content for m in messages if isinstance(m, (HumanMessage, AIMessage))]
        adjusted_msgs_content = [m['content'] for m in adjusted_messages if m['role'] != 'system']
        
        # Calculate how many were removed from the start
        removed_count = len(current_msgs_content) - len(adjusted_msgs_content)
        
        if removed_count > 0:
            print(f"[Memory] {removed_count} messages flagged for removal.")
            
            # Identify the actual objects to remove
            # We assume the oldest non-system messages are the ones removed.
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
                # 5. Summarize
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
                
                # 6. Archive to RAG
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                formatted_summary = f"[{timestamp}] Archived Conversation:\n{summary_text}"
                rag_executor.add_documents_from_text([formatted_summary])
                print(f"[Memory] Archived summary: {summary_text[:50]}...")
                
                # 7. Update State (Remove old messages)
                # We use RemoveMessage with the ID of the messages to delete them from the store.
                delete_ops = [RemoveMessage(id=m.id) for m in msgs_to_remove if m.id]
                return {"messages": delete_ops}

    except Exception as e:
        print(f"[Memory] Error in management: {e}")
        
    return {}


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
    # [CHANGED] Add search_long_term_memory to safe tools
    safe_tools = get_wikipedia_tools() + [search_long_term_memory]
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
    workflow.add_node("memory_manager", memory_management_node) # NEW NODE

    # Flow
    workflow.add_edge(START, "analyzer")
    workflow.add_edge("analyzer", "agent")
    
    # Routing from Agent: To Tools OR Style Transfer
    workflow.add_conditional_edges("agent", route_after_agent)
    
    # Tools go back to Agent
    workflow.add_edge("safe_tools", "agent")
    workflow.add_edge("sensitive_tools", "agent")
    
    # Style Transfer -> Memory Manager -> END
    workflow.add_edge("style_transfer", "memory_manager")
    workflow.add_edge("memory_manager", END)

    app = workflow.compile(
        checkpointer=memory,
        interrupt_before=["sensitive_tools"]
    )
    return app

# 9. Running the Session
async def run_session():
    print("=" * 60)
    print("HyperClova X: Two-Stage (Logic -> Style) Agent [Streaming Mode]")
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
                # Refresh state at start of loop to ensure commands and logs see the latest
                current_state = await agent.aget_state(config)

                user_input = input("\nYou: ").strip()
                if user_input.lower() in ["quit", "exit"]: break
                
                # Commands
                if user_input == "/status":
                    vals = current_state.values
                    print(f"[STATUS] Level: {vals.get('intimacy_level')} | Mood: {vals.get('user_mood')}")
                    print(f"[PERSONA] Calling you: {vals.get('nickname')} | Relation: {vals.get('relation_type')}")
                    continue
                if user_input == "/boost":
                    curr = current_state.values.get("intimacy_level", 0)
                    await agent.aupdate_state(config, {"intimacy_level": min(100, curr + 10)})
                    print(f"Boosted to {min(100, curr + 10)}")
                    continue
                if user_input == "/reset":
                    # Clear message history on reset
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

                if not user_input: continue

                inputs = {"messages": [HumanMessage(content=user_input)]}
                
                # Run Graph with Streaming Events
                print(f"[Level {current_state.values.get('intimacy_level', 0)}] AI: ", end="", flush=True)
                
                final_content = ""
                
                async for event in agent.astream_events(inputs, config=config, version="v1"):
                    kind = event["event"]
                    
                    # Detect Tool Calls (Approval Request)
                    if kind == "on_chain_end" and event["name"] == "agent":
                        # Check if tool was called in the output
                        pass # Typically handled by state inspection, but astream_events makes it harder to pause.
                             # For streaming, we rely on the loop checking state AFTER execution, 
                             # or we catch the 'sensitive_tools' transition if we want to support interrupt.
                             # IMPORTANT: astream_events will run until interrupt.
                    
                    # Stream Style Transfer Output
                    if kind == "on_chat_model_stream":
                        # We want to stream ONLY the final style transfer node's output.
                        # We can check metadata tags or look at the sequence.
                        # Assuming the last node running is style_transfer.
                        # Or strictly check 'langgraph_node' in metadata if available.
                        if event.get("metadata", {}).get("langgraph_node") == "style_transfer":
                            content = event["data"]["chunk"].content
                            if content:
                                print(content, end="", flush=True)
                                final_content += content

                # Handle Tool Approval (Interrupt)
                # If graph paused at 'sensitive_tools', we need to handle it.
                state = await agent.aget_state(config)
                if state.next and state.next[0] == "sensitive_tools":
                    print("\n\n" + "🚨 Approval Request")
                    last_msg = state.values["messages"][-1]
                    for tc in last_msg.tool_calls:
                        print(f"🛠️  {tc['name']} args={tc['args']}")
                    
                    if input("Approve? (y/n): ").lower() == "y":
                        # Continue streaming for the tool output/subsequent response
                        async for event in agent.astream_events(None, config=config, version="v1"):
                             if event["event"] == "on_chat_model_stream" and event.get("metadata", {}).get("langgraph_node") == "style_transfer":
                                content = event["data"]["chunk"].content
                                if content:
                                    print(content, end="", flush=True)
                    else:
                        print("❌ Rejected")
                        rejection_msgs = [ToolMessage(tool_call_id=tc['id'], content="User rejected.") for tc in last_msg.tool_calls]
                        await agent.aupdate_state(config, {"messages": rejection_msgs}, as_node="sensitive_tools")
                        async for event in agent.astream_events(None, config=config, version="v1"):
                             if event["event"] == "on_chat_model_stream" and event.get("metadata", {}).get("langgraph_node") == "style_transfer":
                                content = event["data"]["chunk"].content
                                if content:
                                    print(content, end="", flush=True)
                
                print("") # Newline after streaming finishes

            except Exception as e:
                print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(run_session())