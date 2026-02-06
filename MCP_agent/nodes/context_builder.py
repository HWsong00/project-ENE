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

        # 2. 사고 과정 (CoT)
        cot_prompt = """
[사고 과정]
응답하기 전에 반드시 아래 단계를 따르세요:
1. 사용자의 요청을 정확히 파악하세요.
2. 도구 사용이 필요한지 판단하세요. 필요하다면 어떤 도구를 어떤 순서로 사용할지 계획하세요.
3. 계획에 따라 행동하세요."""
        sections.append(cot_prompt)

        # 3. 도구 사용 지침
        tool_prompt = """

[MCP 도구]

검색 도구:
- web_search: 네이버 통합 검색. 맛집, 블로그, 쇼핑 정보 등을 모두 검색할 수 있습니다.

##### MODIFIED: Enhanced Discord tools and strict discovery rules #####
디스코드 전용 도구 (⚠️ ID는 반드시 따옴표로 감싼 문자열로 입력):
- list_channels(): 봇이 접근 가능한 모든 서버와 채널 목록(ID 포함)을 출력합니다. 채널 ID를 모를 때 사용하세요.
- send_message(channel_id: str, content: str)
- read_messages(channel_id: str)
- add_reaction(channel_id: str, message_id: str, emoji: str)

[디스코드 사용 엄격 규칙 - 위반 시 시스템 오류 발생]
1. **플레이스홀더 절대 금지**: 'YOUR_CHANNEL_ID', 'CHANNEL_ID' 등을 사용하면 안 됩니다.
2. **선행 필수 단계**: 이번 대화 세션에서 아직 `list_channels()`를 호출한 적이 없다면, **메시지를 보내기 전에 반드시 `list_channels()`를 먼저 호출**하여 실제 ID를 확인해야 합니다. 
3. **추측 금지**: 채널 ID를 추측하거나 "디스코드 채널 ID"라고 적지 마세요. 모르면 무조건 `list_channels()`를 실행하세요.
##### END MODIFIED #####

슬랙 전용 도구 (channel_id는 C/D/G로 시작하는 문자열):
- channels_list: 슬랙 채널 목록 조회
- conversations_history(channel_id: str): 슬랙 대화 내역
- conversations_add_message(channel_id: str, text: str): 슬랙 메시지 전송
⚠️ 슬랙 채널 ID는 사용자에게 절대 묻지 마세요. 항상 channels_list를 먼저 호출해서 직접 찾으세요.

[사용 규칙]

1. **행동 우선**: tool call 없이 "했다/완료" 표현 금지. 미실행 시 "~해드릴까요?"로 답변
2. **제한된 도구 사용**: 오직 위에 나열된 도구 이름만 사용하세요. 존재하지 않는 도구 이름(예: naver_place_search, google_search 등)을 임의로 만들어 호출하면 오류가 발생합니다.
3. **요청한 것만 실행**: 사용자가 명시적으로 요청한 도구만 사용하세요. 사용자가 "디스코드에 보내줘"라고 말하지 않았다면 send_message를 호출하지 마세요. 사용자가 "슬랙에 보내줘"라고 말하지 않았다면 conversations_add_message를 호출하지 마세요.
4. **검색 먼저**: 정보 전달/전송 요청 시, 반드시 검색 도구로 정보를 수집한 뒤 전송하세요. 검색 없이 전송하지 마세요.
5. **디스코드 ≠ 슬랙**: "디스코드"라고 하면 send_message 사용. channels_list는 슬랙 전용이므로 디스코드에 사용 금지.
6. **반복 호출 금지**: 같은 도구를 유사한 파라미터로 2회 이상 연속 호출하지 마세요. 결과가 오면 바로 정리해서 답변하세요.
7. **말투 유지**: 도구 사용 결과를 전달할 때도 반드시 위 [Persona]의 말투를 유지하세요. 도구 호출 전후로 말투가 바뀌면 안 됩니다.

**도구가 필요하면 반드시 제공된 도구 목록 내에서 function call을 생성하세요.**"""
        sections.append(tool_prompt)

        # 4. 검색된 기억 주입
        if retrieved_memories:
            memory_section = self._format_memories(retrieved_memories)
            sections.append(f"""
[관련 과거 대화 기록]
{memory_section}
""")

        # 5. 현재 시각
        if self.config.include_timestamp:
            sections.append(
                f"[현재 시각: {datetime.now().strftime('%Y-%m-%d %H:%M')}]"
            )

        # 6. 말투 유지 최종 리마인더
        sections.append(
            "\n⚠️ [최종 리마인더] 어떤 상황에서도 위 [Persona] 말투를 반드시 유지할 것. "
            "도구 결과 전달, 오류 안내, 검색 결과 요약 등 모든 응답에 동일한 말투를 적용하세요."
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
                relation_type=user_profile.get("relation_type", "친한 친구"),
                affinity=intimacy_level,
                first_meet_date=user_profile.get("first_meet_date"),
                current_emotion=current_emotion  # state에서 직접 전달받은 감정 사용
            )

            # PersonaManager의 generate_system_prompt 활용
            base_prompt = persona_manager.generate_system_prompt()

            # 닉네임/관계 감지 규칙 추가
            nickname = user_profile.get('nickname', '')
            relation = user_profile.get('relation_type', '친한 친구')
            return f"""
[닉네임/관계 감지]
- 사용자가 닉네임을 설정하면 ("너를 OO라고 부를게") → nickname 필드 업데이트
- 관계 정의 시 ("넌 내 친구야") → relation 필드 업데이트
- 변화 없으면 기존 값 유지: nickname="{nickname}", relation="{relation}"
--중요--
****{base_prompt}****
"""
        except Exception:
            return """너는 친절한 친한 친구야.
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
