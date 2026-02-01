"""Discord Tools - Mock implementation"""
from typing import Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field


class SendDiscordMessageInput(BaseModel):
    """Input for sending a Discord message"""

    channel_id: str = Field(description="Discord channel ID or name")
    message: str = Field(description="Message content to send")


class GetDiscordServersInput(BaseModel):
    """Input for getting Discord servers (no parameters needed)"""

    pass


class GetDiscordChannelsInput(BaseModel):
    """Input for getting Discord channels"""

    server_id: str = Field(description="Discord server ID")


class SendDiscordDMInput(BaseModel):
    """Input for sending a Discord DM"""

    user_id: str = Field(description="Discord user ID")
    message: str = Field(description="Message content to send")


class SendDiscordMessageTool(BaseTool):
    """Tool for sending messages to Discord channels"""

    name: str = "send_discord_message"
    description: str = "Send a message to a Discord channel"
    args_schema: Type[BaseModel] = SendDiscordMessageInput

    def _run(self, channel_id: str, message: str) -> str:
        """Send a Discord message (mock)"""
        return f"[MOCK] Discord message sent to {channel_id}: {message}"


class GetDiscordServersTool(BaseTool):
    """Tool for getting list of Discord servers"""

    name: str = "get_discord_servers"
    description: str = "Get list of Discord servers the bot is connected to"
    args_schema: Type[BaseModel] = GetDiscordServersInput

    def _run(self) -> list[dict]:
        """Get Discord servers (mock)"""
        return [
            {"id": "123456", "name": "Dev Server"},
            {"id": "789012", "name": "Community Server"},
        ]


class GetDiscordChannelsTool(BaseTool):
    """Tool for getting channels in a Discord server"""

    name: str = "get_discord_channels"
    description: str = "Get channels in a Discord server"
    args_schema: Type[BaseModel] = GetDiscordChannelsInput

    def _run(self, server_id: str) -> list[dict]:
        """Get Discord channels (mock)"""
        return [
            {"id": "ch1", "name": "general", "type": "text"},
            {"id": "ch2", "name": "voice-chat", "type": "voice"},
            {"id": "ch3", "name": "announcements", "type": "text"},
        ]


class SendDiscordDMTool(BaseTool):
    """Tool for sending direct messages on Discord"""

    name: str = "send_discord_dm"
    description: str = "Send a direct message to a Discord user"
    args_schema: Type[BaseModel] = SendDiscordDMInput

    def _run(self, user_id: str, message: str) -> str:
        """Send a Discord DM (mock)"""
        return f"[MOCK] DM sent to user {user_id}: {message}"


def get_discord_tools():
    """Get all Discord tools"""
    return [
        SendDiscordMessageTool(),
        GetDiscordServersTool(),
        GetDiscordChannelsTool(),
        SendDiscordDMTool(),
    ]
