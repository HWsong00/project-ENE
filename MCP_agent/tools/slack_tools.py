"""Slack Tools - Mock implementation"""
from typing import Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field


class SendSlackMessageInput(BaseModel):
    """Input for sending a Slack message"""

    channel: str = Field(description="Slack channel name (e.g., #general)")
    message: str = Field(description="Message content to send")


class GetSlackChannelsInput(BaseModel):
    """Input for getting Slack channels (no parameters needed)"""

    pass


class GetSlackMessagesInput(BaseModel):
    """Input for getting Slack messages"""

    channel: str = Field(description="Slack channel name")
    limit: int = Field(default=10, description="Maximum number of messages to retrieve")


class SendSlackMessageTool(BaseTool):
    """Tool for sending messages to Slack channels"""

    name: str = "send_slack_message"
    description: str = "Send a message to a Slack channel"
    args_schema: Type[BaseModel] = SendSlackMessageInput

    def _run(self, channel: str, message: str) -> str:
        """Send a Slack message (mock)"""
        return f"[MOCK] Message sent to {channel}: {message}"


class GetSlackChannelsTool(BaseTool):
    """Tool for getting list of Slack channels"""

    name: str = "get_slack_channels"
    description: str = "Get list of available Slack channels"
    args_schema: Type[BaseModel] = GetSlackChannelsInput

    def _run(self) -> list[str]:
        """Get Slack channels (mock)"""
        return ["#general", "#dev", "#random", "#announcements"]


class GetSlackMessagesTool(BaseTool):
    """Tool for getting recent messages from a Slack channel"""

    name: str = "get_slack_messages"
    description: str = "Get recent messages from a Slack channel"
    args_schema: Type[BaseModel] = GetSlackMessagesInput

    def _run(self, channel: str, limit: int = 10) -> list[dict]:
        """Get Slack messages (mock)"""
        return [
            {
                "user": "user1",
                "text": f"Mock message {i} in {channel}",
                "timestamp": f"2025-01-{20 + i}",
            }
            for i in range(min(limit, 5))
        ]


def get_slack_tools():
    """Get all Slack tools"""
    return [
        SendSlackMessageTool(),
        GetSlackChannelsTool(),
        GetSlackMessagesTool(),
    ]
