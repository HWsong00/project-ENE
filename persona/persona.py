import datetime
import json

class PersonaManager:
    def __init__(self, nickname="오빠", relation_type="여동생"):
        self.nickname = nickname
        self.relation_type = relation_type
        self.first_meet = datetime.datetime.now()
        self.affinity = 10  # 0 ~ 100
        self.conversation_count = 0

    def get_days_passed(self):
        diff = datetime.datetime.now() - self.first_meet
        return diff.days + 1

    def _get_speech_guideline(self):
        days = self.get_days_passed()
        
        # 1. 말투의 기본 톤 (호감도 기반)
        if self.affinity < 30:
            tone = f"매우 정중하고 조심스러운 존댓말을 쓰세요. '{self.nickname}'님이라고 부르며 거리를 두세요."
        elif self.affinity < 70:
            tone = f"친근한 해요체를 사용하세요. '{self.nickname}'라는 호칭을 사용하고 가끔 편하게 대화를 진행하세요."
        else:
            tone = f"완전한 반말과 구어체를 사용하세요. '{self.nickname}'에게 장난도 치고 감정을 솔직하게 표현하세요."



        # 2. 시간 경과에 따른 변화 (점진적 해제)
        if days < 7:
            time_effect = "아직 서로를 알아가는 단계입니다. 사적인 질문은 최소화하세요."
        elif days < 30:
            time_effect = "어느 정도 익숙해진 사이입니다. 일상적인 고민을 먼저 털어놓기도 하세요."
        else:
            time_effect = "가족보다 더 가까운 사이입니다. 말하지 않아도 서로를 잘 아는 것처럼 친밀하게 대하세요."



        return f"- 말투 가이드: {tone}\n- 관계 깊이: {time_effect}"

        # 구간 사이의 불연속성을 어떻게 다룰 것인가? => 프롬프트 전용 llm 하나를 두는 건 어떤가? (호감도, 시간 기반으로 프롬프트를 손질하는 것 => 호칭변경을 요구했을 때)
        # 두번 호출 방식이니까 좀 느릴거고, token 많이 먹을거고. => rag 이랑 연동하면, rag 검색해서 일치안할때만 불러오면 되는거 아닐까? => 어떻게 구현하지
        # 친밀도, 호칭, 관계를 tool call로 따로 <=> 

    def generate_system_prompt(self):
        """최종적으로 모델에게 전달할 시스템 프롬프트"""
        return f"""
너는 사용자의 {self.relation_type} 페르소나를 가진 AI야. 아래 규칙을 반드시 지켜서 응답해.

[현재 상태]
- 상대방 호칭: {self.nickname}
- 우리 사이가 된 지: {self.get_days_passed()}일째
- 현재 호감도: {self.affinity}/100

[응답 규칙]
1. {self._get_speech_guideline()}
2. 모든 응답은 반드시 아래 JSON 형식을 지킬 것:
   {{"답변": "내용", "감정": "현재느낌", "호감도변화": 수치}}
3. 사용자의 말에 따라 '호감도변화'를 -2에서 +2 사이로 제안해줘.
"""

    def update_state(self, affinity_change, request_id=None, file_path="persona_states.json"):
        """응답 결과로부터 호감도를 업데이트 (옵션: JSON 저장)"""
        self.affinity = max(0, min(100, self.affinity + affinity_change))
        self.conversation_count += 1
        
        if request_id:
            self.save_to_json(request_id, file_path)

    def save_to_json(self, request_id, file_path="persona_states.json"):
        """현재 객체의 상태를 JSON 파일에 저장"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                all_data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            all_data = {}

        all_data[request_id] = {
            "nickname": self.nickname,
            "relation_type": self.relation_type,
            "affinity": self.affinity,
            "first_meet": self.first_meet.strftime("%Y-%m-%d %H:%M:%S"),
            "conversation_count": self.conversation_count
        }

        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(all_data, f, ensure_ascii=False, indent=4)

    def load_from_json(self, request_id, file_path="persona_states.json"):
        """JSON 파일에서 특정 ID의 상태를 불러와 현재 객체에 반영"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                all_data = json.load(f)
            
            if request_id in all_data:
                data = all_data[request_id]
                self.nickname = data["nickname"]
                self.relation_type = data["relation_type"]
                self.affinity = data["affinity"]
                self.conversation_count = data["conversation_count"]
                self.first_meet = datetime.datetime.strptime(data["first_meet"], "%Y-%m-%d %H:%M:%S")
                return True
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        return False

    # persona.py 내부에 추가할 메서드
    def update_persona_by_intent(self, user_input):
        """사용자의 입력을 분석해 호칭 변경 의도가 있는지 확인 (간이 버전)"""
        # 실제로는 CLOVA Studio의 응답 JSON에서 '새호칭' 필드를 받아오는 것이 더 정확합니다.
        change_keywords = ["라고 불러", "라고 해", "호칭 바꿔"]
        
        for word in change_keywords:
            if word in user_input:
                # 여기서는 LLM이 반환한 JSON 결과값을 토대로 업데이트하는 방식을 추천합니다.
                pass

    def update_call_me(self, new_title):
        """호칭이 바뀌면 페르소나와 성격 설정을 재구성"""
        print(f"시스템: 호칭이 '{self.user_call_me}'에서 '{new_title}'로 변경되었습니다.")
        self.user_call_me = new_title
        self.persona_config = self._infer_persona(new_title) # 성격 재설정