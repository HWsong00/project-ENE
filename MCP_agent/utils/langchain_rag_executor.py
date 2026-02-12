import os
import uuid
import time
from typing import List
from langchain_community.chat_models import ChatClovaX
from langchain_community.embeddings import ClovaXEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
import chromadb

class LangChainRAGExecutor:
    def __init__(self, api_key, request_id, host='clovastudio.stream.ntruss.com'):
        # 환경 변수 설정
        os.environ["NCP_CLOVASTUDIO_API_KEY"] = api_key
        os.environ["NCP_CLOVASTUDIO_REQUEST_ID"] = request_id
        
        self.llm = ChatClovaX(
            model="HCX-003",
            ncp_clovastudio_api_key=api_key,
            ncp_clovastudio_request_id=request_id
        )
        
        self.embeddings = ClovaXEmbeddings(
            model="bge-m3",
            ncp_clovastudio_api_key=api_key,
            ncp_clovastudio_request_id=request_id
        )
        
        # 벡터 DB 초기화 (로컬 저장)
        self.persist_directory = "./chroma_db"
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.vectorstore = Chroma(
            client=self.client,
            collection_name="conversation_history",
            embedding_function=self.embeddings,
            collection_metadata={"hnsw:space": "cosine"}
        )
        
        # RAG 프롬프트 정의 (더 엄격한 지침 추가)
        self.template = """당신은 과거 대화 기록을 참고하는 전문 AI 어시스턴트입니다.
반드시 아래의 지침을 따르세요:
1. 답변을 하기 전에 '대화 문맥(Context)'에 질문과 관련된 정보가 있는지 가장 먼저 확인하세요.
2. 만약 문맥에 정보가 있다면, "과거 대화에 따르면..." 또는 "이전에 말씀하신 대로..."와 같이 언급하며 답변하세요.
3. 문맥에 정보가 있는데도 "모른다"거나 "저장하지 않는다"고 답변하는 것은 오답입니다.
4. 문맥에 정보가 전혀 없을 때만 기존 지식을 활용하세요.

#오늘의 날짜와 시간:
{current_date}

#대화 문맥(Context):
{context}

#질문(Question):
{question}

#답변(Answer):"""
        
        self.prompt = ChatPromptTemplate.from_template(self.template)
        self.rag_chain = self._get_chain()

    def add_documents_from_text(self, text_list: List[str]):
        """텍스트 리스트를 받아 벡터 스토어에 추가합니다."""
        documents = [Document(page_content=text, metadata={"timestamp": time.time()}) for text in text_list]
        for doc in documents:
            self.vectorstore.add_documents([doc])
            time.sleep(0.1)
        
    def _format_docs(self, docs):
        """검색된 문서들을 하나의 문자열로 포맷팅합니다."""
        if not docs:
            return "과거 대화 기록에서 관련 내용을 찾을 수 없습니다."
        return "\n\n".join(f"--- 과거 기록 ---\n{doc.page_content}" for doc in docs)

    def ask(self, question: str, original_user_input: str = None):
        """RAG 체인을 통해 질문에 답변합니다. original_user_input이 있으면 검색 쿼리로 사용합니다."""
        import sys
        current_date_str = time.strftime("%Y-%m-%d %H:%M:%S")
        
        # 검색은 원본 유저 질문(노이즈 적음)으로 수행, 프롬프트는 전체 맥락(question) 사용
        search_query = original_user_input if original_user_input else question
        
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": 5}) # 검색 개수 증가
        retrieved_docs = retriever.invoke(search_query)
        
        print(f"\n[RAG 디버그] 검색 쿼리: {search_query}")
        print(f"[RAG 디버그] 검색된 문서 수: {len(retrieved_docs)}")
        for i, doc in enumerate(retrieved_docs):
            print(f"  - 결과 {i+1}: {doc.page_content[:50]}...")
        sys.stdout.flush()

        input_data = {
            "question": question, 
            "current_date": current_date_str,
            "context": self._format_docs(retrieved_docs)
        }
        
        # 이미 검색된 문맥을 직접 주입하는 간단한 체인으로 실행
        chain = self.prompt | self.llm | StrOutputParser()
        return chain.invoke(input_data)

    def _get_chain(self):
        # ask에서 직접 제어하므로 __init__의 기본 체인은 보조 용도로만 유지
        from operator import itemgetter
        return (
            {
                "context": itemgetter("question") | self.vectorstore.as_retriever(search_kwargs={"k": 3}) | self._format_docs, 
                "question": itemgetter("question"),
                "current_date": itemgetter("current_date")
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def parse_summaries_file(self, file_path: str):
        if not os.path.exists(file_path):
            return []
        
        new_summaries = []
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            blocks = content.split("-" * 50)
            for block in blocks:
                block = block.strip()
                if block:
                    new_summaries.append(block)
        return new_summaries

    def sync_summaries(self, file_path: str):
        """기존 DB를 초기화하고 파일의 최신 내용을 동기화하여 중복을 방지합니다."""
        # 기존 컬렉션 비우기 (Chroma의 경우 컬렉션 삭제 후 재생성 또는 delete 사용)
        try:
            ids = self.vectorstore.get()['ids']
            if ids:
                self.vectorstore.delete(ids)
                print(f"[RAG] 기존 벡터 DB {len(ids)}개 항목을 초기화했습니다.")
        except Exception:
            pass

        summaries = self.parse_summaries_file(file_path)
        if summaries:
            self.add_documents_from_text(summaries)
            print(f"[RAG] {len(summaries)}개의 요약본을 새롭게 로드했습니다.")
