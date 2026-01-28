"""Google Calendar Tools - Async Fixed Version"""
import sys
import asyncio
from pathlib import Path
from typing import Optional, Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field

# 경로 설정
sys.path.insert(0, str(Path(__file__).parent.parent))
from google_calendar_service import GoogleCalendarService

async def get_async_calendar_service():
    """비동기로 서비스를 초기화하여 반환합니다."""
    service_obj = GoogleCalendarService()
    await service_obj.initialize() # 여기서 비동기 인증을 기다림
    return service_obj

# --- Input Schemas ---
class CreateEventInput(BaseModel):
    title: str = Field(description="Event title")
    start_time: str = Field(description="Start time in ISO format (e.g., 2026-01-21T19:00:00)")
    end_time: str = Field(description="End time in ISO format")
    description: str = Field(default="", description="Event description")
    attendees: str = Field(default="", description="Comma-separated email addresses")

class GetEventsInput(BaseModel):
    date: str = Field(default="", description="Date in YYYY-MM-DD format")
    max_results: int = Field(default=10, description="Maximum number of events")

class DeleteEventInput(BaseModel):
    event_id: str = Field(description="Event ID to delete")

class UpdateEventInput(BaseModel):
    event_id: str = Field(description="Event ID to update")
    title: Optional[str] = Field(default=None, description="New title")
    start_time: Optional[str] = Field(default=None, description="New start time")
    end_time: Optional[str] = Field(default=None, description="New end time")
    description: Optional[str] = Field(default=None, description="New description")

# --- Tools ---
class CreateCalendarEventTool(BaseTool):
    name: str = "create_calendar_event"
    description: str = "Create a new event in Google Calendar"
    args_schema: Type[BaseModel] = CreateEventInput

    def _run(self, *args, **kwargs):
        raise NotImplementedError("Use _arun for async execution")

    async def _arun(self, title: str, start_time: str, end_time: str, description: str = "", attendees: str = "") -> dict:
        service = await get_async_calendar_service()
        attendee_list = [{"email": e.strip()} for e in attendees.split(",") if e.strip()]
        
        event = service.create_event(
            summary=title,
            start={'dateTime': start_time, 'timeZone': 'Asia/Seoul'},
            end={'dateTime': end_time, 'timeZone': 'Asia/Seoul'},
            description=description,
            attendees=attendee_list if attendee_list else None,
        )
        return {"status": "success", "id": event.get("id"), "link": event.get("htmlLink")}

class GetCalendarEventsTool(BaseTool):
    name: str = "get_calendar_events"
    description: str = "Get events from Google Calendar"
    args_schema: Type[BaseModel] = GetEventsInput

    def _run(self, *args, **kwargs):
        raise NotImplementedError("Use _arun")

    async def _arun(self, date: str = "", max_results: int = 10) -> list[dict]:
        service = await get_async_calendar_service()
        events = service.get_events(date=date if date else None, max_results=max_results)
        return [{"id": e.get("id"), "title": e.get("summary"), "start": e.get("start")} for e in events]

class DeleteCalendarEventTool(BaseTool):
    name: str = "delete_calendar_event"
    description: str = "Delete an event from Google Calendar"
    args_schema: Type[BaseModel] = DeleteEventInput

    def _run(self, *args, **kwargs):
        raise NotImplementedError("Use _arun")

    async def _arun(self, event_id: str) -> str:
        service = await get_async_calendar_service()
        return service.delete_event(event_id)

class UpdateCalendarEventTool(BaseTool):
    name: str = "update_calendar_event"
    description: str = "Update an existing event in Google Calendar"
    args_schema: Type[BaseModel] = UpdateEventInput

    def _run(self, *args, **kwargs):
        raise NotImplementedError("Use _arun")

    async def _arun(self, event_id: str, **kwargs) -> dict:
        service = await get_async_calendar_service()
        event = service.update_event(event_id=event_id, **kwargs)
        return {"id": event.get("id"), "status": "updated"}

def get_calendar_tools():
    return [
        CreateCalendarEventTool(),
        GetCalendarEventsTool(),
        DeleteCalendarEventTool(),
        UpdateCalendarEventTool(),
    ]