from clovastudio_executor import CLOVAStudioExecutor
from http import HTTPStatus
import requests

class ChatCompletionExecutor(CLOVAStudioExecutor):
    def __init__(self, host, api_key, request_id):
        super().__init__(host, api_key, request_id)

    def execute(self, completion_request, stream=True):
        headers = {
            # 상위 클래스 __init__에서 이미 'Bearer ' 처리가 된 self._api_key 사용
            'Authorization': self._api_key,
            'X-NCP-CLOVASTUDIO-REQUEST-ID': self._request_id,
            'Content-Type': 'application/json; charset=utf-8',
            'Accept': 'text/event-stream' if stream else 'application/json'
        }

        # 최신 엔드포인트 경로 반영: /v1/chat-completions/{modelName}
        model_name = completion_request.get("modelName", "HCX-003")
        endpoint_url = f"https://{self._host}/v1/chat-completions/{model_name}"



        with requests.post(endpoint_url, headers=headers, json=completion_request, stream=stream) as r:
            if stream:
                if r.status_code == HTTPStatus.OK:
                    response_data = ""
                    for line in r.iter_lines():
                        if line:
                            decoded_line = line.decode("utf-8")
                            # print(decoded_line) # verbose log 제거
                            response_data += decoded_line + "\n"
                    return response_data
                else:
                    raise ValueError(f"오류 발생: HTTP {r.status_code}, 메시지: {r.text}")
            else:
                if r.status_code == HTTPStatus.OK:
                    return r.json()
                else:
                    raise ValueError(f"오류 발생: HTTP {r.status_code}, 메시지: {r.text}")
