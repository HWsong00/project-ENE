from example_chating import ChatCompletionExecutor, extract_completed_message
import http.client
from dotenv import load_dotenv
import os
from persona import PersonaManager

load_dotenv()
api_keys=os.getenv('API_KEY')


# CLOVA Studio에서 발급받은 정보로 교체
HOST = 'clovastudio.stream.ntruss.com'
API_KEY = api_keys  # 'Bearer ' 없이 입력해도 됨
REQUEST_ID = "your-request-id-here"

# ChatCompletionExecutor 인스턴스 생성
executor = ChatCompletionExecutor(HOST, API_KEY, REQUEST_ID)

persona = PersonaManager(nickname="마스터", relation_type="AI 비서")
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
print(completed_message) 