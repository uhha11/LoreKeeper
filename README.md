# 🗡️ LoreKeeper: 소설 설정 검증 AI Agent

LoreKeeper는 소설 작가와 편집자를 위한 **설정 일치성 검증 AI 어시스턴트**입니다.

작품의 기본 설정(Lore)을 입력하면, 새로 작성된 원고 속 등장인물·세계관·고유명사·맞춤법 등에 설정 붕괴나 오류가 없는지 **다중 AI 에이전트**가 꼼꼼히 검토하고 수정안을 제안합니다.

---

## ✨ 주요 기능

- **RAG 기반 설정집 구축**: 설정 텍스트를 FAISS 벡터 DB로 변환하여 에이전트들이 필요할 때마다 정확하게 검색(MMR 방식)
- **멀티 에이전트 검증 시스템 (LangGraph)**: 역할이 분리된 ReAct 에이전트가 병렬/순차로 원고를 검토
  - 👤 **Character Agent** — 등장인물(이름, 성별, 직위 등)의 설정 일치 여부
  - 🗺️ **Plot Agent** — 지명/장소 설정 및 세계관 분위기 적합성
  - ⚔️ **Information Agent** — 무기명, 기술명, 화폐 등 고유명사와 경제 단위
  - 📝 **Spelling Agent** — 맞춤법, 띄어쓰기, 문장 표현
  - 👑 **Supervisor Agent** — 피드백 취합 → 중복 제거 → 최종 마크다운 리포트 생성
- **동적 검토 전략**: 이전 에이전트가 발견한 오류 맥락을 다음 에이전트가 인지하고 집중 검토
- **멀티턴 이력 관리**: `MemorySaver`를 활용하여 세션별 스레드를 유지하고, 검증 이력을 누적 저장

---

## 🏗️ 아키텍처

```
┌─────────────────────────────────────────────────┐
│                  설정집 입력                      │
│                     ↓                            │
│         FAISS 벡터 DB (RAG)                      │
│          ↙         ↘                             │
│  ┌──────────┐  ┌──────────┐                      │
│  │Character │  │ Spelling │   ← Phase 1 (병렬)   │
│  └────┬─────┘  └────┬─────┘                      │
│       └──────┬───────┘                           │
│              ↓                                   │
│         ┌────────┐                               │
│         │  Plot  │   ← Phase 2 (순차)            │
│         └───┬────┘                               │
│             ↓                                    │
│         ┌────────┐                               │
│         │  Info  │                                │
│         └───┬────┘                               │
│             ↓                                    │
│       ┌───────────┐                              │
│       │Supervisor │   → 최종 리포트               │
│       └───────────┘                              │
└─────────────────────────────────────────────────┘
```

---

## ⚙️ 설치 및 실행

### 사전 요구 사항

- Python 3.10+
- Azure OpenAI 리소스 (GPT-4o + text-embedding-3-small 배포 필요)

### 1. 프로젝트 클론 및 패키지 설치

```bash
git clone https://github.com/your-username/LoreKeeper.git
cd LoreKeeper
pip install -r requirements.txt
```

### 2. 환경 변수 설정

`.env.example`을 복사하여 `.env` 파일을 생성하고, Azure OpenAI 정보를 입력합니다.

```bash
cp .env.example .env
```

```env
AOAI_ENDPOINT="https://your-resource-name.openai.azure.com/"
AOAI_API_KEY="your-azure-openai-api-key"
AOAI_DEPLOY_GPT4O_MINI="gpt-4o-mini"
AOAI_DEPLOY_GPT4O="gpt-4o"
AOAI_DEPLOY_EMBED_3_LARGE="text-embedding-3-large"
AOAI_DEPLOY_EMBED_3_SMALL="text-embedding-3-small"
AOAI_DEPLOY_EMBED_ADA="text-embedding-ada-002"
AOAI_API_VERSION="2024-08-01-preview"
```

> ⚠️ `.env` 파일은 `.gitignore`에 포함되어 있어 Git에 커밋되지 않습니다.

### 3. 실행

```bash
streamlit run app.py
```

브라우저에서 `http://localhost:8501` 으로 접속합니다.

---

## 📁 프로젝트 구조

```
.
├── app.py                 # Streamlit UI 및 메인 실행 엔트리포인트
├── graph_builder.py       # LangGraph StateGraph 기반 멀티 에이전트 워크플로우
├── requirements.txt       # 의존성 패키지 목록
├── .env.example           # 환경 변수 템플릿 (API 키 미포함)
├── .gitignore             # Git 추적 제외 파일 목록
└── core/
    ├── __init__.py        # 모듈 익스포트
    ├── agents.py          # 5개 에이전트 프롬프트 및 실행 로직
    ├── rag.py             # FAISS 벡터 DB 초기화 및 문서 검색 (Retriever)
    └── schema.py          # AgentFeedback, ReviewResult Pydantic 스키마
```

---

## 💡 사용 방법

1. 화면 좌측에 작품의 **설정집(Lore)** 을 입력하고 **[설정집 DB 적용]** 버튼 클릭
2. 아래 텍스트 에디터에 **검증할 원고**를 입력
3. **[설정 검증 시작]** 버튼을 누르면 에이전트들이 설정집을 기반으로 원고를 검토
4. 우측에서 **최종 수정 권고안**과 **에이전트별 상세 피드백** 확인

> 에이전트들은 내부적으로 `search_setting` Tool을 자율적으로 사용하여 설정집을 검색하고,
> Structured Output을 통해 오류 여부를 판정합니다.

---

## 🔧 다른 LLM으로 전환하기

`app.py`의 LLM 초기화 부분과 `core/rag.py`의 임베딩 부분만 수정하면 다른 LLM으로 쉽게 전환할 수 있습니다.

<details>
<summary><b>Ollama 로컬 LLM (무료, API 키 불필요)</b></summary>

```bash
pip install langchain-ollama langchain-huggingface sentence-transformers
ollama pull qwen3:14b
```

```python
# app.py
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3:14b", temperature=0)
```

```python
# core/rag.py
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
```

> ⚠️ Ollama 사용 시 **tool calling을 지원하는 모델**이 필요합니다 (qwen3, llama3.1 등).
> Gemma3 등은 tool calling 미지원으로 에러가 발생합니다.

</details>

<details>
<summary><b>Anthropic Claude</b></summary>

```bash
pip install langchain-anthropic
```

```python
# app.py
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    temperature=0
)
```

</details>

<details>
<summary><b>Google Gemini</b></summary>

```bash
pip install langchain-google-genai
```

```python
# app.py
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)
```

</details>

---

## 🛠️ 기술 스택

- **LLM**: [Azure OpenAI](https://azure.microsoft.com/ko-kr/products/ai-services/openai-service) (GPT-4o)
- **임베딩**: Azure OpenAI text-embedding-3-small
- **RAG**: [FAISS](https://github.com/facebookresearch/faiss) 벡터 검색 (MMR)
- **에이전트 프레임워크**: [LangGraph](https://github.com/langchain-ai/langgraph) + [LangChain](https://github.com/langchain-ai/langchain)
- **UI**: [Streamlit](https://streamlit.io)

---

## 📄 라이선스

MIT License
