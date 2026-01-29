# Refactoring Summary: Native LangGraph Architecture (Hybrid HITL)

## Overview
We have refactored the agent from a high-level `create_agent` wrapper to a native **LangGraph `StateGraph`** implementation. This shifts the agent from a "black box" pre-built chain to a fully transparent and customizable state machine.

## Key Changes

### 1. **Native `StateGraph` Implementation**
- **Before:** Used `langchain.agents.create_agent` and `HumanInTheLoopMiddleware`. The control flow was hidden inside the library.
- **After:** Explicitly defined a `StateGraph` with `agent`, `safe_tools` (Wikipedia), and `sensitive_tools` (Calendar/Slack/Discord) nodes.
- **Why:** To align with SOTA agent architectures (2025/2026 standards) that require granular control over the decision-making loop.

### 2. **Hybrid Human-in-the-Loop (HITL)**
- **Before:** All tools required approval or none (binary choice).
- **After:** Implemented a **"Hybrid" permission system**:
    - **Safe Tools (Wikipedia):** Execute automatically for seamless information retrieval.
    - **Sensitive Tools (Calendar, Messenger):** Trigger an interrupt (`interrupt_before=["sensitive_tools"]`) requiring explicit user approval.
- **Why:** Balances **safety** (preventing unwanted actions) with **usability** (reducing friction for harmless queries).

### 3. **Wikipedia Tool Integration**
- **Feature:** Added a `wikipedia_search` tool for general knowledge retrieval.
- **Behavior:** The agent uses this tool to answer factual questions and is instructed to cite the source in its final response.

### 4. **Explicit State Management & Continuous Chat**
- **State:** Defined a strongly-typed `AgentState` using `TypedDict`.
- **Flow:** The `custom_tool_route` logic naturally handles conversational turns, safe tool turns, and sensitive tool turns without specialized execution loops.

## Why This is Better
1.  **Extensibility:** You can now easily insert a "Planner" node before the "Agent" node to decompose complex tasks.
2.  **Control:** You have full visibility into every step of the execution (Event -> Node -> State Update).
3.  **Stability:** Removing higher-level wrappers reduces the risk of breaking changes in the library abstractions.

## Next Steps
-   **Environment Setup:** Ensure `OPENAI_API_KEY` and `GOOGLE_CREDENTIALS_JSON` are set in your `.env` file.
