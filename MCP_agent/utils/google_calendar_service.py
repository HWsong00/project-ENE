"""
Google Calendar Service
OAuth 인증 후 Google Calendar API 사용
"""
from datetime import datetime

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from .google_calendar_oauth import authenticate


class GoogleCalendarService:
    """Google Calendar API 서비스"""

    def __init__(self):
        self.service = None

    async def initialize(self):
        """비동기로 인증 정보를 가져와 서비스를 빌드합니다."""
        from .google_calendar_oauth import authenticate
        # 여기서 await를 사용해 실제 Credentials 객체를 받아옵니다.
        creds = await authenticate() 
        self.service = build('calendar', 'v3', credentials=creds)
        return self
    
    def create_event(self, **kwargs):
        return self.service.events().insert(calendarId='primary', body=kwargs).execute()

    def get_events(
        self,
        date: str | None = None,
        max_results: int = 10,
        calendar_id: str = 'primary'
    ) -> list[dict]:
        """
        캘린더 이벤트 조회

        Args:
            date: 조회할 날짜 (YYYY-MM-DD), None이면 오늘부터
            max_results: 최대 결과 수
            calendar_id: 캘린더 ID

        Returns:
            이벤트 리스트
        """
        try:
            if date:
                # 특정 날짜의 이벤트
                time_min = f"{date}T00:00:00+09:00"
                time_max = f"{date}T23:59:59+09:00"
            else:
                # 현재 시간부터
                now = datetime.utcnow().isoformat() + 'Z'
                time_min = now
                time_max = None

            params = {
                'calendarId': calendar_id,
                'timeMin': time_min,
                'maxResults': max_results,
                'singleEvents': True,
                'orderBy': 'startTime',
            }

            if time_max:
                params['timeMax'] = time_max

            events_result = self.service.events().list(**params).execute()
            events = events_result.get('items', [])

            return events

        except HttpError as error:
            print(f"❌ 이벤트 조회 실패: {error}")
            raise

    def update_event(
        self,
        event_id: str,
        summary: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        description: str | None = None,
        calendar_id: str = 'primary'
    ) -> dict:
        """
        캘린더 이벤트 수정

        Args:
            event_id: 수정할 이벤트 ID
            summary: 새 제목
            start_time: 새 시작 시간
            end_time: 새 종료 시간
            description: 새 설명
            calendar_id: 캘린더 ID

        Returns:
            수정된 이벤트 객체
        """
        try:
            # 기존 이벤트 가져오기
            event = self.service.events().get(
                calendarId=calendar_id,
                eventId=event_id
            ).execute()

            # 수정할 필드만 업데이트
            if summary is not None:
                event['summary'] = summary
            if description is not None:
                event['description'] = description
            if start_time is not None:
                event['start'] = {
                    'dateTime': start_time,
                    'timeZone': 'Asia/Seoul',
                }
            if end_time is not None:
                event['end'] = {
                    'dateTime': end_time,
                    'timeZone': 'Asia/Seoul',
                }

            updated_event = self.service.events().update(
                calendarId=calendar_id,
                eventId=event_id,
                body=event
            ).execute()

            print(f"✅ 이벤트 수정됨: {updated_event.get('htmlLink')}")
            return updated_event

        except HttpError as error:
            print(f"❌ 이벤트 수정 실패: {error}")
            raise

    def delete_event(self, event_id: str, calendar_id: str = 'primary') -> str:
        """
        캘린더 이벤트 삭제

        Args:
            event_id: 삭제할 이벤트 ID
            calendar_id: 캘린더 ID

        Returns:
            확인 메시지
        """
        try:
            self.service.events().delete(
                calendarId=calendar_id,
                eventId=event_id
            ).execute()

            print(f"✅ 이벤트 삭제됨: {event_id}")
            return f"Event {event_id} deleted successfully"

        except HttpError as error:
            print(f"❌ 이벤트 삭제 실패: {error}")
            raise


# 테스트용
if __name__ == "__main__":
    # 서비스 초기화
    cal_service = GoogleCalendarService()

    # 오늘 이벤트 조회
    print("\n📅 오늘의 일정:")
    today = datetime.now().strftime("%Y-%m-%d")
    events = cal_service.get_events(date=today)

    if not events:
        print("일정이 없습니다.")
    else:
        for event in events:
            start = event['start'].get('dateTime', event['start'].get('date'))
            print(f"- {start}: {event['summary']}")
