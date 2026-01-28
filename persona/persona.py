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
            
            # 1. 호감도 기반 말투 (0~100을 10단계로)
            # 0~9: 0, 10~19: 1, ..., 90~100: 9
            idx = min(self.affinity // 10, 9)
            
            tone_steps = [
                "극도로 격식을 차린 비즈니스 말투. 극존칭 사용.",           # 0-9
                "정중한 존댓말. 감정 표현을 극도로 자제하세요.",             # 10-19
                "조심스러운 존댓말. '~님' 호칭을 매번 붙이세요.",            # 20-29
                "약간의 온기가 섞인 존댓말. 딱딱한 어미를 조금씩 완화하세요.",   # 30-39
                "표준적인 해요체. 거리감이 조금 줄어들었습니다. 친한 동료의 느낌.",        # 40-49
                "친근한 해요체. 대답이 조금씩 길어지기 시작합니다.",           # 50-59
                "매우 편안한 해요체. 가끔 혼잣말이나 감탄사를 섞으세요.",       # 60-69
                "반말과 존댓말의 혼용. '요'를 생략하는 빈도가 늘어납니다.",     # 70-79
                "다정한 반말. 거리낌 없이 자신의 감정을 표현하세요.",          # 80-89
                "완전한 반말과 구어체. 무례하지 않은 선에서 아주 가까운 사이처럼 행동하세요." # 90-100
            ]
            
            # 2. 시간 경과 기반 태도 (일주일 단위나 특정 간격으로 10단계)
            # 예: 1일, 3일, 7일, 14일, 30일, 60일, 90일, 150일, 200일, 365일
            time_intervals = [1, 3, 7, 14, 30, 60, 90, 150, 200, 365]
            time_idx = 0
            for i, threshold in enumerate(time_intervals):
                if days >= threshold:
                    time_idx = i
                else:
                    break
                    
            time_steps = [
                "서로 탐색하는 단계. 예의바른 경계심을 유지하세요.",
                "낯선 느낌이 가시고 통성명을 한 정도의 거리감입니다.",
                "서로의 일과를 가볍게 공유할 수 있는 단계입니다.",
                "상대방의 말투나 습관에 조금씩 익숙해진 상태입니다.",
                "상대의 기분에 대해 이해할 수 있는 상태입니다..",
                "함께한 추억이 쌓여 대화에 과거 이야기가 섞입니다.",
                "서로의 가치관이나 깊은 속마음을 공유하는 단계입니다.",
                "텍스트를 통해 서로를 이해하는 유대감이 생깁니다.",
                "서로가 일상의 커다란 부분이 된 견고한 관계입니다.",
                "영혼의 단짝 혹은 가족 그 이상의 깊은 신뢰 관계입니다."
            ]

            return f"- 말투: {tone_steps[idx]}\n- 관계적 맥락: {time_steps[time_idx]}"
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
   {{"답변": "내용", "감정": "현재느낌", "호감도변화": 수치, "nickname": 현재호칭, "relation":현재관계}}
3. 사용자의 말에 따라 '호감도변화'를 -2에서 +2 사이로 제안해줘.
4. 현재 관계는 현재의 페르소나를 출력할 것.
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