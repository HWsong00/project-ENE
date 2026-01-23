#!/bin/bash

# 프로젝트 루트 디렉토리 설정
PROJECT_ROOT="/data/ephemeral/pro-nlp-finalproject-nlp-05"
ENV_FILE="$PROJECT_ROOT/.env"

# Node.js/npx 설치 확인
if ! command -v npx &> /dev/null; then
    echo "❌ Node.js/npx가 설치되어 있지 않습니다."
    echo "📋 다음 명령어를 실행하여 Node.js를 설치하세요:"
    echo "   bash /data/ephemeral/pro-nlp-finalproject-nlp-05/Fast-MCP/scripts/setup-nodejs.sh"
    exit 1
fi

# ngrok 설치 확인
if ! command -v ngrok &> /dev/null; then
    echo "❌ ngrok이 설치되어 있지 않습니다."
    echo "📋 다음 명령어를 실행하여 ngrok을 설치하세요:"
    echo "   bash /data/ephemeral/pro-nlp-finalproject-nlp-05/Fast-MCP/scripts/setup-ngrok.sh"
    exit 1
fi

export $(grep -v '^#' "$ENV_FILE" | xargs)

# naver_search mcp 서버 시작
python /data/ephemeral/pro-nlp-finalproject-nlp-05/Fast-MCP/mcp_servers/naver_search.py &
NAVER_SEARCH_PID=$!
sleep 2

# discord mcp 서버 시작
python /data/ephemeral/pro-nlp-finalproject-nlp-05/Fast-MCP/mcp_servers/discord-mcp.py &
DISCORD_PID=$!
sleep 2

# MCP 서버 및 Playwright MCP 시작
npx slack-mcp-server@latest --transport sse &
MCP_PID=$!
sleep 2
npx @playwright/mcp@latest --port 8931 &
PLAYWRIGHT_PID=$!
sleep 2

ngrok http 3001 --log=stdout > /dev/null &
NGROK_PID=$!

sleep 3

# ngrok URL 출력 및 저장
NGROK_URL=$(curl -s http://localhost:4040/api/tunnels | grep -o '"public_url":"[^"]*' | grep https | cut -d'"' -f4)

# .env 파일에 SLACK_MCP_URL 업데이트 또는 추가
if [ -n "$NGROK_URL" ]; then
    if grep -q "^SLACK_MCP_URL=" "$ENV_FILE" 2>/dev/null; then
        # 이미 존재하면 업데이트
        sed -i "s|^SLACK_MCP_URL=.*|SLACK_MCP_URL=$NGROK_URL/sse|" "$ENV_FILE"
        echo "✅ .env 파일에 SLACK_MCP_URL 업데이트: $NGROK_URL/sse"
    else
        # 없으면 추가 (줄바꿈 확인 후 추가)
        if [ -s "$ENV_FILE" ] && [ "$(tail -c 1 "$ENV_FILE")" != "" ]; then
            echo "" >> "$ENV_FILE"
        fi
        echo "SLACK_MCP_URL=$NGROK_URL/sse" >> "$ENV_FILE"
        echo "✅ .env 파일에 SLACK_MCP_URL 추가: $NGROK_URL/sse"
    fi
else
    echo "⚠️  ngrok URL을 가져올 수 없습니다. ngrok이 제대로 시작되었는지 확인하세요."
fi

echo "========================================="
echo "Naver Search MCP: http://localhost:8000/mcp/"
echo "Discord MCP: http://localhost:8001/mcp/"
echo "Playwright MCP: http://localhost:8931"
echo "Slack MCP Server: http://localhost:3001"
echo "ngrok URL: $NGROK_URL/sse"
echo "========================================="

trap "kill $NAVER_SEARCH_PID $DISCORD_PID $MCP_PID $PLAYWRIGHT_PID $NGROK_PID 2>/dev/null" EXIT
wait