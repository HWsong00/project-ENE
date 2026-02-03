import sys
import os
import asyncio
from typing import Optional

from fastmcp import FastMCP

# Add MCP_agent directory to path to import utils
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
mcp_agent_dir = os.path.join(project_root, "MCP_agent")
sys.path.append(mcp_agent_dir)

try:
    from utils.google_calendar_service import GoogleCalendarService
except ImportError as e:
    
    print(f"Error importing GoogleCalendarService: {e}")
    sys.exit(1)

# Initialize FastMCP
mcp = FastMCP("Google Calendar MCP")

# Global service instance
calendar_service = GoogleCalendarService()

async def ensure_service():
    """Ensure the service is initialized (authenticated)"""
    if not calendar_service.service:
        print("Initializing Google Calendar Service...")
        await calendar_service.initialize()

@mcp.tool()
async def list_calendar_events(
    date: Optional[str] = None, 
    max_results: int = 10, 
    calendar_id: str = 'primary'
) -> str:
    """
    List google calendar events.
    
    Args:
        date: Date to filter events (YYYY-MM-DD). If None, lists upcoming events from now.
        max_results: Maximum number of events to return.
        calendar_id: Calendar ID (default: primary).
    """
    await ensure_service()
    
    try:
        events = calendar_service.get_events(date=date, max_results=max_results, calendar_id=calendar_id)
        if not events:
            return "No events found."
            
        result = []
        for event in events:
            start = event['start'].get('dateTime', event['start'].get('date'))
            summary = event.get('summary', '(No Title)')
            event_id = event.get('id')
            link = event.get('htmlLink')
            result.append(f"- [{start}] {summary} (ID: {event_id})")
            
        return "\n".join(result)
    except Exception as e:
        return f"Error listing events: {str(e)}"

@mcp.tool()
async def create_calendar_event(
    summary: str,
    start_time: str,
    end_time: str,
    description: Optional[str] = None,
    location: Optional[str] = None
) -> str:
    """
    Create a new event in the primary calendar.
    
    Args:
        summary: Title of the event.
        start_time: Start time in ISO format (e.g., 2023-10-25T14:00:00).
        end_time: End time in ISO format (e.g., 2023-10-25T15:00:00).
        description: Description of the event.
        location: Location of the event.
    """
    await ensure_service()
    
    event_body = {
        'summary': summary,
        'description': description,
        'location': location,
        'start': {
            'dateTime': start_time,
            'timeZone': 'Asia/Seoul',
        },
        'end': {
            'dateTime': end_time,
            'timeZone': 'Asia/Seoul',
        },
    }
    
    try:
        # The existing create_event method in GoogleCalendarService takes kwargs as body
        # But looking at the file I read, it does: self.service.events().insert(..., body=kwargs).execute()
        # So I should pass the dict as kwargs.
        
        # Wait, let's double check create_event signature in the file I read.
        # def create_event(self, **kwargs):
        #    return self.service.events().insert(calendarId='primary', body=kwargs).execute()
        
        # So yes, I can pass unpacking the dictionary.
        result = calendar_service.create_event(**event_body)
        return f"Event created successfully: {result.get('htmlLink')}"
    except Exception as e:
        return f"Error creating event: {str(e)}"

@mcp.tool()
async def update_calendar_event(
    event_id: str,
    summary: Optional[str] = None,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
    description: Optional[str] = None
) -> str:
    """
    Update an existing calendar event.
    
    Args:
        event_id: The ID of the event to update.
        summary: New title.
        start_time: New start time (ISO format).
        end_time: New end time (ISO format).
        description: New description.
    """
    await ensure_service()
    
    try:
        result = calendar_service.update_event(
            event_id=event_id,
            summary=summary,
            start_time=start_time,
            end_time=end_time,
            description=description
        )
        return f"Event updated successfully: {result.get('htmlLink')}"
    except Exception as e:
        return f"Error updating event: {str(e)}"

@mcp.tool()
async def delete_calendar_event(event_id: str) -> str:
    """
    Delete a calendar event.
    
    Args:
        event_id: The ID of the event to delete.
    """
    await ensure_service()
    
    try:
        result = calendar_service.delete_event(event_id=event_id)
        return result
    except Exception as e:
        return f"Error deleting event: {str(e)}"

if __name__ == "__main__":
    # MCP server listens on port 8002 with HTTP transport
    mcp.run(transport="http", host="localhost", port=8002, path="/mcp/")
