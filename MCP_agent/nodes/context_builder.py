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
        # 2. 도구 사용 지침
        tool_prompt = """

[MCP 도구]

1. **웹 검색**: web_search, naver_blog_search

2. **쇼핑 검색**: naver_shopping_search

3. **장소 검색**: naver_place_search

4. **브라우저**: browser_navigate → browser_extract_text (순서 필수)

5. **디스코드**: send_message, read_messages, add_reaction

6. **슬랙**: channels_list, conversations_history, conversations_add_message

[사용 규칙]

1. **행동 우선**: tool call 없이 "했다/완료" 표현 금지. 미실행 시 "~해드릴까요?" 형태로 답변

2. **검색 구분**: 일반→web_search, 맛집/장소→naver_place_search, 쇼핑/제품→naver_shopping_search

3. **브라우저**: navigate 후 반드시 extract_text 호출

4. **채널 ID 구분 (혼동 금지)**:

   - 디스코드: 숫자만 (예: 1329707718696767542) → send_message

   - 슬랙: C/D/G로 시작 (예: C01234567) → conversations_add_message

   - 슬랙 ID 모르면 channels_list 먼저 호출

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
