import warnings
from typing import Type

import wikipedia
from langchain.tools import BaseTool
from pydantic import BaseModel, Field

# wikipedia 라이브러리 내부의 BeautifulSoup 파서 관련 경고 무시
warnings.filterwarnings("ignore", category=UserWarning, module='wikipedia')

# 언어 설정 (한국어)
wikipedia.set_lang("ko")

class WikipediaSearchInput(BaseModel):
    """Wikipedia 검색을 위한 입력"""
    query: str = Field(description="검색할 키워드 또는 주제")

class WikipediaSearchTool(BaseTool):
    """Wikipedia에서 정보를 검색하는 도구"""
    name: str = "wikipedia_search"
    description: str = "위키백과에서 사실 정보, 역사, 정의 또는 일반 지식을 검색할 때 사용합니다."
    args_schema: Type[BaseModel] = WikipediaSearchInput

    def _run(self, query: str) -> str:
        """Wikipedia 검색 실행"""
        try:
            # 요약 정보 가져오기 (문장 수 제한)
            summary = wikipedia.summary(query, sentences=3)
            return summary
        except wikipedia.exceptions.DisambiguationError as e:
            # 동음이의어 처리: 가능한 옵션들 반환
            options = ", ".join(e.options[:5])
            return f"검색어가 모호합니다. 다음 중 하나를 선택해주세요: {options}"
        except wikipedia.exceptions.PageError:
            return "해당 주제에 대한 문서를 찾을 수 없습니다."
        except Exception as e:
            return f"검색 중 오류가 발생했습니다: {str(e)}"

    async def _arun(self, query: str) -> str:
        """비동기 실행 (동기 함수 래핑)"""
        return self._run(query)

def get_wikipedia_tools():
    """Wikipedia 도구 목록 반환"""
    return [WikipediaSearchTool()]
import warnings
from typing import Type

import wikipedia
from langchain.tools import BaseTool
from pydantic import BaseModel, Field

# wikipedia 라이브러리 내부의 BeautifulSoup 파서 관련 경고 무시
warnings.filterwarnings("ignore", category=UserWarning, module='wikipedia')

# 언어 설정 (한국어)
wikipedia.set_lang("ko")

class WikipediaSearchInput(BaseModel):
    """Wikipedia 검색을 위한 입력"""
    query: str = Field(description="검색할 키워드 또는 주제")

class WikipediaSearchTool(BaseTool):
    """Wikipedia에서 정보를 검색하는 도구"""
    name: str = "wikipedia_search"
    description: str = "Use this tool to search for factual information, history, definitions, or general knowledge on Wikipedia."
    args_schema: Type[BaseModel] = WikipediaSearchInput

    def _run(self, query: str) -> str:
        """Wikipedia 검색 실행"""
        try:
            # 요약 정보 가져오기 (문장 수 제한)
            summary = wikipedia.summary(query, sentences=3)
            return summary
        except wikipedia.exceptions.DisambiguationError as e:
            # 동음이의어 처리: 가능한 옵션들 반환
            options = ", ".join(e.options[:5])
            return f"검색어가 모호합니다. 다음 중 하나를 선택해주세요: {options}"
        except wikipedia.exceptions.PageError:
            return "해당 주제에 대한 문서를 찾을 수 없습니다."
        except Exception as e:
            return f"검색 중 오류가 발생했습니다: {str(e)}"

    async def _arun(self, query: str) -> str:
        """비동기 실행 (동기 함수 래핑)"""
        return self._run(query)

def get_wikipedia_tools():
    """Wikipedia 도구 목록 반환"""
    return [WikipediaSearchTool()]
