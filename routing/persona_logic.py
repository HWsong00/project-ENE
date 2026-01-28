import datetime

class PersonaManager:
    def __init__(self, nickname="오빠", relation_type="여동생", affinity=0, first_meet_date=None):
        self.nickname = nickname
        self.relation_type = relation_type
        self.affinity = affinity  # 0 ~ 100
        
        if first_meet_date:
            if isinstance(first_meet_date, str):
                self.first_meet = datetime.datetime.fromisoformat(first_meet_date)
            else:
                self.first_meet = first_meet_date
        else:
            self.first_meet = datetime.datetime.now()

    def get_days_passed(self):
        diff = datetime.datetime.now() - self.first_meet
        return diff.days + 1

    def _get_speech_guideline(self):
        days = self.get_days_passed()
        
        # 1. Base Tone based on Affinity
        if self.affinity < 30:
            tone = f"매우 정중하고 조심스러운 존댓말을 쓰세요. '{self.nickname}'님이라고 부르며 거리를 두세요."
        elif self.affinity < 70:
            tone = f"친근한 해요체를 사용하세요. '{self.nickname}'라는 호칭을 사용하고 가끔 편하게 대화를 진행하세요."
        else:
            tone = f"완전한 반말과 구어체를 사용하세요. '{self.nickname}'에게 장난도 치고 감정을 솔직하게 표현하세요."

        # 2. Time-based depth
        if days < 7:
            time_effect = "아직 서로를 알아가는 단계입니다. 사적인 질문은 최소화하세요."
        elif days < 30:
            time_effect = "어느 정도 익숙해진 사이입니다. 일상적인 고민을 먼저 털어놓기도 하세요."
        else:
            time_effect = "가족보다 더 가까운 사이입니다. 말하지 않아도 서로를 잘 아는 것처럼 친밀하게 대하세요."

        return f"""
        [TONE GUIDELINES]
        - 호칭: {self.nickname} ({self.relation_type} 관계)
        - 어조: {tone}
        - 관계 깊이: {time_effect} (만난 지 {days}일째)
        """

    def get_style_prompt(self, user_mood="Normal"):
        """
        Generates the full prompt for the Style Transfer Node.
        """
        guideline = self._get_speech_guideline()
        
        return f"""
        [TARGET PERSONA]
        {guideline}

        [USER MOOD]
        {user_mood} (이 기분에 공감하거나 반응해 줄 것)
        """
