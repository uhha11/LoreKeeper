import os
import streamlit as st
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import FAISS

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

@st.cache_resource
def get_embeddings():
    """
    확장성을 위해 추상화된 임베딩 인터페이스.
    환경 변수 인식 오류를 방지하기 위해 api_version을 명시적으로 지정함.
    """
    return AzureOpenAIEmbeddings(
        azure_endpoint=os.getenv("AOAI_ENDPOINT"),
        api_key=os.getenv("AOAI_API_KEY"),
        azure_deployment=os.getenv("AOAI_DEPLOY_EMBED_3_SMALL"),
        api_version="2024-02-01"
    )

@st.cache_resource
def init_rag_db(setting_text: str):
    """
    설정집 텍스트를 기반으로 FAISS 벡터 DB를 초기화하고 검색기(Retriever)를 반환함.
    """
    try:
        embeddings = get_embeddings()

        # [수정] chunk_size 300→600
        # 이유: 300자는 너무 작아서 인물 목록·설정 단락이 중간에 잘림.
        # 예) "매, 난, 국, 죽" 같은 열거형 목록이 두 청크로 쪼개지면
        #     MMR이 유사 청크를 걸러낼 때 절반만 LLM에 전달될 수 있음.
        # 600자면 대부분의 설정 단락이 한 청크 안에 온전히 담김.
        #
        # [수정] chunk_overlap 100→150
        # 이유: 청크 경계에서 문장이 잘릴 때 앞뒤 문맥 유실 최소화.
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        texts = text_splitter.split_text(setting_text)

        if not texts:
            texts = ["기본 설정이 없습니다. (빈 설정집)"]

        vectorstore = FAISS.from_texts(texts, embeddings)

        # k: 10→4로 축소
        # ReAct 에이전트가 search_setting을 여러 번 호출하면
        # 매 호출마다 k개 청크가 메시지에 누적되어 토큰 초과 발생
        # chunk_size=600 기준 4개 = 약 2400자 = 약 1500토큰으로 제한
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,
                "fetch_k": 20,
                "lambda_mult": 0.75
            }
        )
    except Exception as e:
        st.error("🚨 설정집 DB(FAISS) 초기화에 실패했습니다. 임베딩 모델 연결 상태를 확인해 주세요.")
        st.info(f"상세 에러 내용: {str(e)}")
        return None


def get_retrieved_context(retriever, query: str) -> str:
    """Retriever를 통해 쿼리와 관련된 문맥을 검색하고 하나의 문자열로 결합함."""
    if retriever is None:
        return "설정집 DB가 초기화되지 않았습니다."
    docs = retriever.invoke(query)
    return "\n".join([doc.page_content for doc in docs])