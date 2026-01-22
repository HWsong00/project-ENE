import os
import json
from datetime import datetime
from completion_executor import ChatCompletionExecutor
from sliding_window_executor import SlidingWindowExecutor
from summary_executor import SummarizationExecutor
from langchain_rag_executor import LangChainRAGExecutor

# 환경 변수 로딩을 위한 시도
try:
    from dotenv import load_dotenv
    # 현재 파일의 디렉토리를 기준으로 .env 파일을 찾음
    env_path = os.path.join(os.path.dirname(__file__), '.env')
    load_dotenv(env_path)
except ImportError:
    pass

# 스트리밍 응답에서 content 부분만 추출
def parse_stream_response(response):
    content_parts = []
    for line in response.splitlines():
        if line.startswith('data:'):
            try:
                data = json.loads(line[5:])
                if 'message' in data and 'content' in data['message']:
                    content_parts.append(data['message']['content'])
            except json.JSONDecodeError:
                continue
    
    content = content_parts[-1] if content_parts else ""
    return content.strip()

# 논스트리밍 응답에서 content 부분만 추출
def parse_non_stream_response(response):
    result = response.get('result', {})
    message = result.get('message', {})
    content = message.get('content', '')
    return content.strip()

def save_summary_to_file(summary, removed_count):
    filename = "removed_summaries.txt"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(filename, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] - 삭제된 메시지 수: {removed_count}\n")
        f.write(f"요약 내용: {summary}\n")
        f.write("-" * 50 + "\n")

def main():
    # 1. 환경 변수에서 설정 로드
    API_KEY = os.getenv('NCP_CLOVASTUDIO_API_KEY')
    REQUEST_ID = os.getenv('NCP_CLOVASTUDIO_REQUEST_ID')
    HOST = 'clovastudio.stream.ntruss.com'

    # 키 유효성 기본 검사
    if not API_KEY or not API_KEY.startswith('nv-'):
        print(f"⚠️ 에러: .env 파일에서 NCP_CLOVASTUDIO_API_KEY를 찾을 수 없거나 형식이 올바르지 않습니다.")
        return

    # 초기 시스템 프롬프트 설정
    system_prompt = "- HyperCLOVA X는 네이버 클라우드의 하이퍼스케일 AI입니다."
    messages = []

    sliding_window_executor = SlidingWindowExecutor(
        host=HOST,
        api_key=API_KEY,
        request_id=REQUEST_ID
    )

    completion_executor = ChatCompletionExecutor(
        host=HOST,
        api_key=API_KEY,
        request_id=REQUEST_ID
    )

    summarization_executor = SummarizationExecutor(
        host=HOST,
        api_key=API_KEY,
        request_id=REQUEST_ID
    )

    # LangChain RAG Executor 초기화
    rag_executor = LangChainRAGExecutor(
        api_key=API_KEY,
        request_id=REQUEST_ID,
        host=HOST
    )

    # 기존 대화 요약본 동기화
    print("[시스템] 과거 대화 기록을 벡터 DB와 동기화 중...")
    rag_executor.sync_summaries("removed_summaries.txt")

    stream = False # LangChain 체인 기본 호출을 위해 스트림은 잠시 꺼둡니다.

    print("=== HyperCLOVA X 대화 시작 (LangChain RAG 적용) ===")
    # --- 설정 영역 ---
    # 슬라이딩 윈도우에서 '응답을 위해 남겨둘 토큰'입니다.
    RESERVE_TOKENS = 1000
    # ------------------

    while True:
        user_input = input("USER: ")
        if user_input.lower() in ['exit', 'quit']:
            break
        
        if not user_input.strip():
            continue

        new_message = {"role": "user", "content": user_input}
        messages.append(new_message)

        # 1. 슬라이딩 윈도우 API 호출
        print(f"\n[디버그] 슬라이딩 윈도우 요청 (응답 예약: {RESERVE_TOKENS} tokens)")
        
        request_data = {
            "modelName": "HCX-003",
            "messages": [{"role": "system", "content": system_prompt}] + messages,
            "maxTokens": RESERVE_TOKENS
        }

        try:
            adjusted_messages = sliding_window_executor.execute(request_data)
            if adjusted_messages == 'Error':
                print("[에러] SlidingWindowExecutor에서 오류가 발생했습니다.")
                continue
            
            # 2. 삭제된 메시지 감지 및 요약
            current_messages_no_system = [m for m in adjusted_messages if m['role'] != 'system']
            removed_count = len(messages) - len(current_messages_no_system)
            
            if removed_count > 0:
                print(f"[시스템] {removed_count}개의 메시지가 삭제되었습니다. 요약을 시작합니다...")
                removed_messages = messages[:removed_count]
                text_to_summarize = " ".join([f"{m['role']}: {m['content']}" for m in removed_messages])
                
                summary_request = {
                    "texts": [text_to_summarize],
                    "autoSentenceSplitter": True,
                    "segCount": -1,
                    "segMaxSize": 1000,
                    "segMinSize": 300,
                    "includeAiFilters": False
                }
                
                try:
                    summary_text = summarization_executor.execute(summary_request)
                    save_summary_to_file(summary_text, removed_count)
                    
                    # 새 요약본을 벡터 DB에도 타임스탬프와 함께 즉시 추가
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    formatted_summary = f"[{timestamp}] - 삭제된 메시지 수: {removed_count}\n요약 내용: {summary_text}"
                    rag_executor.add_documents_from_text([formatted_summary])
                    print(f"[시스템] 요약본이 저장 및 벡터 DB에 반영되었습니다.")
                except Exception as e:
                    print(f"[시스템] 요약 실패: {e}")
                
                messages = current_messages_no_system

        except Exception as e:
            print(f"[에러] API 호출 중 문제가 발생했습니다: {e}")
            continue

        # 3. LangChain RAG를 통한 답변 생성
        try:
            # 현재 슬라이딩 윈도우의 컨텍스트를 질문에 포함시켜 전달 (단기 기억 유지)
            # (또는 프롬프트를 수정하여 history를 따로 받게 할 수도 있음)
            context_with_history = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
            full_query = f"이전 대화 맥락:\n{context_with_history}\n\n현재 질문: {user_input}"
            
            response_text = rag_executor.ask(full_query, original_user_input=user_input)

            assistant_message = {"role": "assistant", "content": response_text}
            messages.append(assistant_message)

            print(f"CLOVA: {response_text}\n")

        except Exception as e:
            print(f"[에러] 답변 생성 중 오류 발생: {e}")

if __name__ == "__main__":
    main()
