"""
Jupyter Notebook에서 사용할 헬퍼 함수
봇 서버(discord_bot.py)가 실행 중이어야 합니다!
"""
import requests


def get_result(guild_id, target_user_id=None, hours=24):
    """
    Discord 메시지를 가져옵니다.
    
    Parameters:
        guild_id (str): Discord 서버 ID
        target_user_id (str, optional): 특정 유저 ID
        hours (int, optional): 최근 몇 시간 (기본값: 24)
    
    Returns:
        str: Discord 메시지 내역
    
    사용 예시 (Jupyter Notebook):
        from discord_helper import get_result
        
        messages = get_result('1234567890', hours=24)
        print(messages)
    """
    url = "http://localhost:8080/get_history"
    
    payload = {
        "guild_id": str(guild_id),
        "hours": hours
    }
    
    if target_user_id:
        payload["target_user_id"] = str(target_user_id)
    
    try:
        response = requests.post(url, json=payload, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            if data.get('success'):
                return data.get('data')
            else:
                return f"⚠️ 오류: {data.get('error')}"
        else:
            return f"❌ HTTP 오류: {response.status_code}"
    
    except requests.exceptions.ConnectionError:
        return "❌ 봇 서버가 실행 중이 아닙니다.\n터미널에서 'python discord_bot.py'를 먼저 실행하세요."
    except Exception as e:
        return f"❌ 오류 발생: {str(e)}"


def check_bot():
    """봇 서버 상태 확인"""
    try:
        response = requests.get("http://localhost:8080/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            status = f"""
✅ 봇 서버 연결 성공!
📛 봇 이름: {data['bot_name']}
📊 서버 수: {data['guilds']}
🌐 서버 주소: http://localhost:8080
"""
            print(status)
            return True
        else:
            print("❌ 봇 서버 응답 오류")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ 봇 서버가 실행 중이 아닙니다.")
        print("터미널에서 'python discord_bot.py'를 먼저 실행하세요.")
        return False
    except Exception as e:
        print(f"❌ 오류: {e}")
        return False