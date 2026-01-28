from example_chating import ChatCompletionExecutor, extract_completed_message
import http.client
from dotenv import load_dotenv
import os
from persona import PersonaManager

load_dotenv()
# CLOVA Studio에서 발급받은 정보로 교체
HOST = 'clovastudio.stream.ntruss.com'
API_KEY = os.getenv('API_KEY')
REQUEST_ID = os.getenv('REQUEST_ID')

# ChatCompletionExecutor 인스턴스 생성
executor = ChatCompletionExecutor(HOST, API_KEY, REQUEST_ID)

# 1. 페르소나 초기화 및 데이터 로드
persona = PersonaManager(nickname="마스터", relation_type="AI 비서")
# 기존 데이터가 있다면 불러오기 (REQUEST_ID를 USER_ID처럼 사용)
if persona.load_from_json(REQUEST_ID):
    print(f"시스템: 기존 데이터를 불러왔습니다. (현재 호감도: {persona.affinity})")
else:
    print("시스템: 신규 사용자입니다. 초기 상태로 시작합니다.")
    persona.affinity = 50

system_prompt = persona.generate_system_prompt()

# 요청 데이터
completion_request = {
    "modelName": "HCX-003",
    "messages": [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": "흑백요리사는 최근에 있는 넷플릭스 예능인데 모르는구나?"
        }
    ],
    "maxTokens": 200,
    "temperature": 0.7,
    "topK": 0,
    "topP": 0.9,
    "repeatPenalty": 5.0,
    "stopBefore": [],
    "includeAiFilters": True
}
try:
    response = executor.execute(completion_request, stream=True)
    print(response)
except ValueError as e:
    print(f"에러: {e}")



completed_message = extract_completed_message(response)
print(f"\nAI 응답: {completed_message}")

# 2. 응답 내용 JSON 파싱 및 상태 업데이트
try:
    import json
    import re
    
    # 텍스트 내에서 JSON 부분만 찾아내기 ( { ... } )
    json_match = re.search(r'\{.*\}', completed_message, re.DOTALL)
    
    if json_match:
        json_str = json_match.group()
        response_data = json.loads(json_str)
        affinity_change = response_data.get("호감도변화", 0)
        
        # print(json.loads(completed_message)['답변'])
        # print(json.loads(completed_message)['nickname'])
        # print(json.loads(completed_message)['relation'])



        print(f"시스템: 호감도 변화 측정됨 ({affinity_change})")
        
        # 상태 업데이트 및 자동 저장
        persona.update_state(affinity_change, request_id=REQUEST_ID)
        print(f"시스템: 현재 호감도 -> {persona.affinity}")
        print(f"시스템: 'persona_states.json'에 저장되었습니다.")
    else:
        print("시스템: 응답에서 JSON 형식을 찾을 수 없습니다.")

except (json.JSONDecodeError, TypeError) as e:
    print(f"시스템: JSON 파싱 에러: {e}")