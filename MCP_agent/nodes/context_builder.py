"""
nodes/context_builder.py - 컨텍스트 빌더 노드 (Standard ReAct)

역할:
- 관련 기억 검색
- 페르소나 + 도구 지침을 통합한 system_prompt 생성
- LLM 호출 없음

Standard ReAct 패턴에서 Agent가 직접 최종 응답을 생성하므로
페르소나 스타일도 여기서 system_prompt에 포함
"""

from typing import Dict, Any, List, Optional, Sequence, Type
from datetime import datetime
from dataclasses import dataclass

from langchain_core.messages import BaseMessage, HumanMessage


@dataclass
class ContextBuilderConfig:
    """컨텍스트 빌더 설정"""
    max_memories: int = 5
    similarity_threshold: float = 0.3
    memory_token_budget: int = 2048
    include_timestamp: bool = True


class ContextBuilderNode:
    """
    컨텍스트 빌더 노드

    역할:
    1. 사용자 메시지에서 검색 쿼리 추출
    2. 관련 장기 기억 검색 (LLM 없음)
    3. 시스템 프롬프트 조립

    기존 analyzer 대비 개선:
    - LLM 호출 제거 (비용/속도 개선)
    - 자동 기억 검색 (도구 호출 불필요)
    """

    def __init__(
        self,
        retriever: "MemoryRetriever",
        persona_manager_cls: Type,
        config: Optional[ContextBuilderConfig] = None
    ):
        """
        Args:
            retriever: 메모리 검색 인터페이스 (검색만)
            persona_manager_cls: PersonaManager 클래스
            config: 빌더 설정
        """
        from memory.interfaces import MemoryRetriever

        self.retriever = retriever
        self.persona_manager_cls = persona_manager_cls
        self.config = config or ContextBuilderConfig()

    async def __call__(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        컨텍스트 빌더 실행 (Standard ReAct)

        Args:
            state: 그래프 상태

        Returns:
            {
                "system_prompt": str,  # 페르소나 + 도구 지침 통합
                "retrieved_memories": List[Dict],
                "context_metadata": Dict
            }
        """
        messages = state.get("messages", [])
        user_id = state.get("user_id", "default")
        intimacy_level = state.get("intimacy_level", 50)
        user_profile = state.get("user_profile", {})
        current_emotion = state.get("current_emotion", "")

        # 1. 사용자 쿼리 추출
        user_query = self._extract_user_query(messages)

        # 2. 관련 기억 검색 (LLM 호출 없음)
        retrieved_memories = []
        if user_query:
            retrieved_memories = self._search_memories(user_query, user_id)

        # 3. 시스템 프롬프트 조립 (페르소나 + 도구 지침 통합)
        system_prompt = self._build_system_prompt(
            retrieved_memories=retrieved_memories,
            user_profile=user_profile,
            intimacy_level=intimacy_level,
            current_emotion=current_emotion
        )

        # 4. 메타데이터
        context_metadata = {
            "user_query": user_query,
            "memories_found": len(retrieved_memories),
            "timestamp": datetime.now().isoformat(),
            "prompt_length": len(system_prompt)
        }

        return {
            "system_prompt": system_prompt,
            "retrieved_memories": retrieved_memories,
            "context_metadata": context_metadata
        }

    def _extract_user_query(self, messages: Sequence[BaseMessage]) -> str:
        """마지막 사용자 메시지 추출"""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                content = msg.content

                if isinstance(content, str):
                    return content

                # 멀티모달 메시지
                if isinstance(content, list):
                    text_parts = [
                        p.get("text", "")
                        for p in content
                        if isinstance(p, dict) and p.get("type") == "text"
                    ]
                    return " ".join(text_parts)

        return ""

    def _search_memories(
        self,
        query: str,
        user_id: str
    ) -> List[Dict[str, Any]]:
        """
        관련 기억 검색

        Args:
            query: 검색 쿼리
            user_id: 사용자 ID

        Returns:
            검색된 기억 리스트
        """
        if not query.strip():
            return []

        try:
            # 임계값 기반 검색
            docs = self.retriever.search_with_threshold(
                query=query,
                k=self.config.max_memories,
                threshold=self.config.similarity_threshold,
                filter={"user_id": user_id} if user_id != "default" else None
            )

            memories = []
            for doc in docs:
                memories.append({
                    "content": doc.content,
                    "score": doc.score,
                    "created_at": doc.created_at or "unknown",
                    "metadata": doc.metadata
                })

            return memories

        except Exception:
            return []

    def _build_system_prompt(
        self,
        retrieved_memories: List[Dict[str, Any]],
        user_profile: Dict[str, Any],
        intimacy_level: int,
        current_emotion: str = ""
    ) -> str:
        """
        시스템 프롬프트 조립 (페르소나 + 도구 지침 통합)

        Standard ReAct 패턴: Agent가 직접 최종 응답까지 생성하므로
        페르소나 스타일을 여기서 포함
        """
        sections = []

        # 1. 페르소나 프롬프트 (PersonaManager 사용)
        persona_prompt = self._build_persona_section(user_profile, intimacy_level, current_emotion)
        sections.append(persona_prompt)

        # 2. 도구 사용 지침
        tool_prompt = """
[기능 및 도구 - MCP 서버]
1. **일반 웹 검색** (web_search): 네이버 검색 API 사용
2. **playwright 브라우저** (browser_navigate, browser_click, browser_extract_text): 복잡한 웹 탐색
3. **디스코드** (send_message, read_messages, add_reaction): 메시지 전송/조회/리액션 (channel_id는 정수)
4. **슬랙** (channels_list, conversations_history, conversations_add_message): 채널 목록, 메시지 조회/전송

### [도구 사용 규칙]
1. **행동 우선 (중요)**:
   - 요청 시 반드시 실제 function call을 생성할 것
   - "보냈습니다", "완료했습니다", "검색했습니다" 등의 완료 표현은 tool 실행 결과를 확인한 후에만 사용
   - tool call 없이 "했다"고 말하는 것은 절대 금지
   - 도구를 사용하지 않았다면 "~해드릴까요?" 또는 "~하려면 채널 ID가 필요해요"처럼 제안형으로 답변
2. **검색 도구 구분**:
   - 일반 검색 → web_search
   - 복잡한 검색 -> browser_* 형태의 도구 사용
3. **브라우저 도구 필수 순서 (중요)**:
   - browser_navigate로 페이지 이동 후, **반드시** browser_extract_text를 호출하여 내용 추출
   - navigate만 하고 끝내면 안 됨! 순서: browser_navigate → browser_extract_text → 사용자에게 결과 전달
   - 예: URL 열기 요청 → navigate → extract_text → 내용 요약해서 답변
4. **복합 요청**: 단계별로 도구 호출 → 결과 확인 → 다음 도구
5. **채널 ID**:
    - 디스코드: 반드시 사용자에게 채널 ID(정수) 요청
    - 슬랙: channels_list 도구로 ID 확인


**도구가 필요하면 반드시 function call을 생성하세요.**"""
        sections.append(tool_prompt)

        # 3. 검색된 기억 주입
        if retrieved_memories:
            memory_section = self._format_memories(retrieved_memories)
            sections.append(f"""
[관련 과거 대화 기록]
{memory_section}
""")

        # 4. 현재 시각
        if self.config.include_timestamp:
            sections.append(
                f"[현재 시각: {datetime.now().strftime('%Y-%m-%d %H:%M')}]"
            )

        return "\n".join(sections)

    def _build_persona_section(
        self,
        user_profile: Dict[str, Any],
        intimacy_level: int,
        current_emotion: str = ""
    ) -> str:
        """페르소나 섹션 생성 (PersonaManager 활용)"""
        try:
            persona_manager = self.persona_manager_cls(
                nickname=user_profile.get("nickname", ""),
                relation_type=user_profile.get("relation_type", "AI 비서"),
                affinity=intimacy_level,
                first_meet_date=user_profile.get("first_meet_date"),
                current_emotion=current_emotion  # state에서 직접 전달받은 감정 사용
            )

            # PersonaManager의 generate_system_prompt 활용
            base_prompt = persona_manager.generate_system_prompt()

            # 닉네임/관계 감지 규칙 추가
            nickname = user_profile.get('nickname', '')
            relation = user_profile.get('relation_type', 'AI 비서')
            return f"""
[닉네임/관계 감지]
- 사용자가 닉네임을 설정하면 ("너를 OO라고 부를게") → nickname 필드 업데이트
- 관계 정의 시 ("넌 내 친구야") → relation 필드 업데이트
- 변화 없으면 기존 값 유지: nickname="{nickname}", relation="{relation}"
--중요--
****{base_prompt}****
"""
        except Exception:
            return """너는 친절한 AI 비서야.
응답 형식: {"답변": "내용", "감정": "", "호감도변화": 0, "nickname": "", "relation": ""}"""

    def _format_memories(self, memories: List[Dict[str, Any]]) -> str:
        """기억 포맷팅"""
        lines = []
        for mem in memories:
            date = str(mem.get("created_at", ""))[:10]
            content = mem["content"]
            score = mem.get("score", 0)

            # 관련도 표시
            relevance = "★★★" if score > 0.7 else "★★" if score > 0.5 else "★"
            lines.append(f"• [{date}] {relevance} {content}")

        return "\n".join(lines)
