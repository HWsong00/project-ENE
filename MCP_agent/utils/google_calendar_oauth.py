import json
import os
import webbrowser
import asyncio
from pathlib import Path
from dotenv import load_dotenv

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
import uvicorn
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow

# OAuth 설정
SCOPES = ['https://www.googleapis.com/auth/calendar']
TOKEN_FILE = Path(__file__).parent / 'token.json'
REDIRECT_URI = 'http://localhost:8080/callback'

load_dotenv()
GOOGLE_CREDENTIALS_RAW = os.getenv('GOOGLE_CREDENTIALS_JSON')
os.environ['OAUTHLIB_INSECURE_TRANSPORT'] = '1'

app = FastAPI()
stop_event = asyncio.Event()
flow = None
credentials = None
server_task = None # 서버 종료를 제어하기 위한 변수

def get_credentials():
    global credentials
    if TOKEN_FILE.exists():
        credentials = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
    if credentials and credentials.valid:
        return credentials
    if credentials and credentials.expired and credentials.refresh_token:
        try:
            credentials.refresh(GoogleRequest())
            save_credentials(credentials)
            return credentials
        except Exception as e:
            print(f"토큰 갱신 실패: {e}")
    return None

def save_credentials(creds):
    with open(TOKEN_FILE, 'w') as token:
        token.write(creds.to_json())
    print(f"인증 토큰 저장됨: {TOKEN_FILE}")

def start_oauth_flow():
    global flow
    if not GOOGLE_CREDENTIALS_RAW:
        print("\n오류: 환경 변수 'GOOGLE_CREDENTIALS_JSON'이 설정되지 않았습니다")
        return False

    client_config = json.loads(GOOGLE_CREDENTIALS_RAW)
    flow = Flow.from_client_config(client_config, scopes=SCOPES, redirect_uri=REDIRECT_URI)
    
    authorization_url, _ = flow.authorization_url(
        access_type='offline',
        include_granted_scopes='true',
        prompt='consent'
    )
    
    print("\n브라우저에서 로그인을 완료해주세요...")
    webbrowser.open(authorization_url)
    return True

@app.get("/callback")
async def oauth_callback(request: Request):
    """인증 완료 후 호출되는 엔드포인트"""
    global flow, credentials
    
    # URL에서 인증 정보 추출
    authorization_response = str(request.url)
    flow.fetch_token(authorization_response=authorization_response)
    
    credentials = flow.credentials
    save_credentials(credentials)

    # 인증 완료 후 서버 종료 이벤트 세팅
    stop_event.set()

    return HTMLResponse(content="""
        <html>
            <body style="font-family: Arial; text-align: center; padding: 50px;">
                <h1 style="color: green;">✅ 인증 완료!</h1>
                <p>Google Calendar 연동이 완료되었습니다.</p>
                <p>이 창을 닫으셔도 됩니다.</p>
                <script>setTimeout(() => { window.close(); }, 2000);</script>
            </body>
        </html>
    """)


async def authenticate():
    global credentials
    credentials = get_credentials()
    if credentials:
        return credentials

    if not start_oauth_flow():
        return None

    # FastAPI 설정
    config = uvicorn.Config(app, port=8080, log_level="error")
    server = uvicorn.Server(config)

    # 서버를 비동기로 실행하면서 stop_event가 세팅될 때까지 대기
    # uvicorn의 내부 루프를 stop_event와 연결하는 방식
    print(f"로컬 서버 시작: {REDIRECT_URI}")
    
    # 서버 실행 태스크 생성
    server_task = asyncio.create_task(server.serve())
    
    # 콜백에서 stop_event.set()을 호출할 때까지 대기
    await stop_event.wait()
    
    # 서버 종료
    server.should_exit = True
    await server_task
    
    print("\n✅ 인증 프로세스 완료. 에이전트로 돌아갑니다.")
    return credentials

if __name__ == "__main__":
    asyncio.run(authenticate())