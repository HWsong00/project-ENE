# GUI + Chatbot 통합 문서

## 개요

두 개의 독립적인 Python 스크립트를 하나의 통합 파일로 병합했습니다.

| 원본 파일 | 역할 | 통합 결과 |
|-----------|------|-----------|
| `clova_mcp_v3_with_HTIL.py` | LangGraph 기반 Clova 챗봇 | 챗봇 로직 유지 |
| `play.py` | PySide6 GUI (ENE 데스크톱 위젯) | GUI 유지 |
| → | **통합** | `clova_mcp_gui.py` |

---

## 핵심 문제점

두 파일 모두 **사용자 입력 대기 루프**를 가지고 있었습니다:

```
clova_mcp_v3_with_HTIL.py:
  while True:
      user_input = input("\n You: ")  # CLI 입력 대기
      ...

play.py:
  app.exec()  # Qt 이벤트 루프 (GUI 입력 대기)
```

**추가 문제:** Qt와 asyncio는 각각 별도의 이벤트 루프를 가짐
- Qt: `app.exec()` → GUI 이벤트 처리
- asyncio: `asyncio.run()` → 비동기 작업 처리
- 두 루프를 별도로 실행하면 충돌 발생 (checkpointer 스레드 문제)

**해결:** `qasync` 라이브러리로 Qt + asyncio를 단일 이벤트 루프로 통합

---

## 통합 아키텍처 (qasync 버전)

```
┌─────────────────────────────────────────────────────────────┐
│                        main()                                │
│  1. QApplication 생성                                        │
│  2. QEventLoop(app) → asyncio 이벤트 루프로 설정             │
│  3. loop.run_until_complete(async_main())                    │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     async_main()                             │
│  1. MemorySaver checkpointer 생성                            │
│  2. create_agent_graph() 비동기 호출                         │
│  3. ENE 위젯 생성 및 표시                                    │
│  4. 앱 종료까지 대기                                         │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     ENE (QWidget)                            │
│  - 데스크톱 캐릭터 위젯 (play.py에서 가져옴)                 │
│  - 우클릭 메뉴: 대화하기, 환경설정, 종료                     │
│  - ChatWindow에 graph/config 전달                            │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   ChatWindow (QWidget)                       │
│  - 채팅 UI (play.py에서 가져옴)                              │
│  - on_send_clicked() → asyncio.create_task(send_message())  │
│  - 모든 비동기 작업은 async/await로 처리                     │
│  - QThread 없음 (단일 이벤트 루프)                           │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│              LangGraph Agent (clova_mcp에서 가져옴)          │
│  analyzer → context_builder → agent ↔ tools → memory_manager │
└─────────────────────────────────────────────────────────────┘
```

---

## 동기 vs 비동기 (이 프로젝트에서)

### 동기 방식 (문제)
```
사용자가 메시지 전송
    ↓
GUI 멈춤 (클릭 안됨, 드래그 안됨)
    ↓
챗봇 응답 기다림... (5초)
    ↓
응답 받음
    ↓
GUI 다시 움직임
```

### 비동기 방식 (해결)
```
사용자가 메시지 전송
    ↓
챗봇한테 요청 보내놓고 → GUI는 계속 동작
    ↓                     (캐릭터 드래그 가능,
    ↓                      애니메이션 재생,
    ↓                      다른 버튼 클릭 가능)
응답 오면 화면에 표시
```

---

## 주요 변경 사항

### 1. qasync로 이벤트 루프 통합

```python
# main() 함수
from qasync import QEventLoop

app = QApplication(sys.argv)
loop = QEventLoop(app)  # Qt 이벤트 루프를 asyncio 루프로 감싸기
asyncio.set_event_loop(loop)

with loop:
    loop.run_until_complete(async_main(app, loop))
```

**장점:**
- 하나의 이벤트 루프에서 Qt 이벤트 + asyncio 작업 모두 처리
- QThread 불필요 → 스레드 충돌 문제 해결
- `asyncio.create_task()`로 비동기 작업 실행

### 2. QThread 제거, async 함수로 변경

| 이전 (QThread) | 현재 (qasync) |
|----------------|---------------|
| `ClovaWorker(QThread)` | 삭제 |
| `worker.start()` | `asyncio.create_task(self.send_message())` |
| 별도 이벤트 루프 | 단일 QEventLoop |

### 3. MemorySaver 사용

```python
# AsyncSqliteSaver → MemorySaver 변경
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()  # 스레드 안전, 동기화 문제 없음
```

**주의:** 프로그램 종료 시 세션 상태(친밀도 등) 소실
- 대화 내용은 `chat_history.json`에 별도 저장됨

### 4. 비동기 명령어 처리 복원

```python
async def handle_command(self, command: str):
    if command == "/status":
        current = await self.graph.aget_state(self.config)  # 비동기 호출 가능
        ...

    if command == "/boost":
        await self.graph.aupdate_state(...)  # 친밀도 즉시 업데이트
        ...
```

### 5. 친밀도 즉시 저장 복원

```python
def on_response_finished(self, result):
    ...
    if affinity_change:
        # 비동기로 친밀도 업데이트
        asyncio.create_task(self.update_intimacy(affinity_change))

async def update_intimacy(self, change: int):
    current = await self.graph.aget_state(self.config)
    ...
    await self.graph.aupdate_state(self.config, {"intimacy_level": new_intimacy}, ...)
```

### 6. HITL 승인 처리

```python
async def execute_graph_with_hitl(self, message: str):
    ...
    if any(name in SENSITIVE_TOOL_NAMES for name in tool_names):
        # QMessageBox는 동기 호출이지만 Qt 이벤트 루프가 계속 동작
        approved = self.show_approval_dialog(last_msg.tool_calls)
        ...
```

---

## 제거된 코드

1. **CLI 입력 루프** (clova_mcp L500-638)
   - `while True: user_input = input()` 제거
   - GUI ChatWindow로 대체

2. **OpenAIWorker** (play.py L12-46)
   - OpenAI API 호출 스레드 제거

3. **ClovaWorker (QThread)**
   - qasync 도입으로 불필요
   - async 함수로 대체

4. **하드코딩된 API 키** (play.py L54)
   - `self.api_key = "sk-proj-..."` 제거
   - 환경변수 사용

---

## 의존성

```
PySide6          # Qt GUI
qasync           # Qt + asyncio 통합 (신규 추가)
langgraph        # 그래프 기반 에이전트
langchain-naver  # Clova LLM
langchain-mcp-adapters  # MCP 도구
python-dotenv    # 환경변수
```

설치:
```bash
uv pip install qasync
```

---

## 파일 구조

```
agent/
├── clova_mcp_v3_with_HTIL.py  # 원본 (CLI 버전)
├── clova_mcp_gui.py           # 통합 (GUI + qasync 버전)
├── Integrated.md              # 이 문서
├── assets/                    # 캐릭터 이미지
│   ├── koishi/happy/
│   ├── aya/happy/
│   ├── marisa/happy/
│   └── cirno/happy/
├── chat_history.json          # 대화 기록 + 설정
├── last_session.txt           # 세션 ID
└── persona_logic.py           # PersonaManager (의존성)
```

---

## 실행 방법

```bash
# 환경변수 설정
export NCP_CLOVASTUDIO_API_KEY="your-api-key"
export NCP_CLOVASTUDIO_REQUEST_ID="your-request-id"

# 실행
cd /Users/yanghyeon-u/Desktop/ENE/MCP_agent/agent
uv run clova_mcp_gui.py
```

---

## 알려진 제한사항

1. **세션 상태 휘발성**: MemorySaver 사용으로 프로그램 종료 시 친밀도/감정 상태 초기화
   - 향후 파일 기반 저장 추가 가능

2. **대화 기록**: `chat_history.json`에 저장되므로 재시작 후에도 유지됨

---

## 트러블슈팅 히스토리

| 문제 | 원인 | 해결 |
|------|------|------|
| Qt cocoa 플러그인 못찾음 | PySide6 재설치 필요 | `uv pip install pyside6 --force-reinstall` |
| "threads can only be started once" | AsyncSqliteSaver가 다른 이벤트 루프에서 초기화됨 | MemorySaver로 변경 |
| GUI 멈춤 | 동기 호출로 메인 스레드 블로킹 | qasync + async/await |
