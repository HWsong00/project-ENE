import discord
from discord.ext import commands
import datetime
import os
from dotenv import load_dotenv
import asyncio
import json
from aiohttp import web


load_dotenv()

intents = discord.Intents.default()
intents.message_content = True
intents.members = True

bot = commands.Bot(command_prefix="!", intents=intents)

# 마지막 읽은 시간을 저장할 임시 변수
last_read_time = None
get_build = os.getenv('SERVER_ID')


async def get_discord_history(bot, guild_id, target_user_id=None, hours=None, last_read_time=None):
    """
    특정 서버의 대화 내역을 불러와 텍스트로 반환합니다.
    """
    guild = bot.get_guild(int(guild_id))
    if not guild:
        return "서버를 찾을 수 없습니다."

    # 시간 설정
    if hours:
        after_time = datetime.datetime.now() - datetime.timedelta(hours=hours)
    elif last_read_time:
        after_time = last_read_time
    else:
        after_time = datetime.datetime.now() - datetime.timedelta(days=1)

    # all_messages = []
    
    # for channel in guild.text_channels:
    #     if channel.permissions_for(guild.me).read_message_history:
    #         try:
    #             async for message in channel.history(limit=100, after=after_time, oldest_first=True):
    #                 if target_user_id is None or str(message.author.id) == str(target_user_id):
    #                     if not message.author.bot:
    #                         all_messages.append(
    #                             f"[{channel.name}] {message.author.display_name}: {message.content}"
    #                         )
    #         except Exception:
    #             continue

    # if not all_messages:
    #     return "해당 조건에 맞는 새로운 대화 내용이 없습니다."
    
    # return "\n".join(all_messages)

    result = {"content": {}}
    
    for channel in guild.text_channels:
        if channel.permissions_for(guild.me).read_message_history:
            try:
                channel_messages = []
                async for message in channel.history(limit=100, after=after_time, oldest_first=True):
                    if target_user_id is None or str(message.author.id) == str(target_user_id):
                        if not message.author.bot:
                            channel_messages.append({
                                "user": message.author.display_name,
                                "text": message.content,
                                "timestamp": message.created_at.strftime("%Y-%m-%d %H:%M:%S")
                            })
                
                # 채널에 메시지가 있으면 추가
                if channel_messages:
                    result["content"][channel.name] = channel_messages
            except Exception:
                continue

    if not result["content"]:
        return {"error": "해당 조건에 맞는 새로운 대화 내용이 없습니다."}
    
    return result

# ==================== HTTP 서버 ====================
async def handle_get_history(request):
    """HTTP 요청을 받아서 Discord 메시지를 반환"""
    try:
        data = await request.json()
        guild_id = data.get('guild_id')
        target_user_id = data.get('target_user_id')
        hours = data.get('hours')
        
        if not guild_id:
            return web.json_response({'error': 'guild_id is required'}, status=400)
        
        # Discord 메시지 가져오기
        result = await get_discord_history(bot, guild_id, target_user_id, hours)
        
        return web.json_response({
            'success': True,
            'data': result
        })
    
    except Exception as e:
        return web.json_response({
            'success': False,
            'error': str(e)
        }, status=500)


async def handle_health(request):
    """봇 상태 확인"""
    return web.json_response({
        'status': 'running',
        'bot_name': bot.user.name if bot.user else 'Not ready',
        'guilds': len(bot.guilds)
    })


@bot.event
async def on_ready():
    print(f'✅ 봇 로그인 완료: {bot.user.name}')
    print(f'📊 서버 수: {len(bot.guilds)}')
    print('🌐 HTTP 서버: http://localhost:8080')
    print('🚀 Jupyter Notebook에서 사용 가능!\n')


async def start_http_server():
    """HTTP 서버 시작"""
    app = web.Application()
    app.router.add_post('/get_history', handle_get_history)
    app.router.add_get('/health', handle_health)
    
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, 'localhost', 8080)
    await site.start()
    print('🌐 HTTP 서버 시작: http://localhost:8080')


async def main():
    """봇과 HTTP 서버를 함께 실행"""
    async with bot:
        # HTTP 서버 시작
        await start_http_server()
        # 봇 시작
        await bot.start(os.getenv('DISCORD_TOKEN'))


if __name__ == "__main__":
    asyncio.run(main())