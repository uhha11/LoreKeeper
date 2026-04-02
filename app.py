import os
import uuid
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI

from core.rag import init_rag_db
from core.schema import deduplicate_feedbacks
from graph_builder import build_graph


def run_graph(app_graph, manuscript: str, setting_text: str, thread_id: str) -> dict:
    """그래프 실행 헬퍼 — initial_state 구성과 invoke를 한 곳에서 관리"""
    initial_state = {
        "manuscript": manuscript,
        "setting_text": setting_text,
        "fb_character": None,
        "fb_spelling": None,
        "fb_plot": None,
        "fb_info": None,
        "feedbacks": [],
        "final_report": "",
    }
    config = {"configurable": {"thread_id": thread_id}}
    return app_graph.invoke(initial_state, config=config)

# ─────────────────────────────────────────────
# 1. 환경 변수 초기화
# ─────────────────────────────────────────────
load_dotenv()

llm = AzureChatOpenAI(
    azure_endpoint=os.getenv("AOAI_ENDPOINT"),
    api_key=os.getenv("AOAI_API_KEY"),
    azure_deployment=os.getenv("AOAI_DEPLOY_GPT4O"),
    api_version="2024-08-01-preview",
    temperature=0
)

# ─────────────────────────────────────────────
# 2. 세션 상태 초기화
# ─────────────────────────────────────────────
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "setting_text" not in st.session_state:
    st.session_state.setting_text = "작품의 기본 설정(Lore)을 입력하세요."
# app_graph를 세션에 캐싱: 매 클릭마다 재생성하지 않아 MemorySaver 맥락 유지
if "app_graph" not in st.session_state:
    st.session_state.app_graph = None
# 사용자별 고유 thread_id: 세션당 한 번만 발급해 체크포인터 충돌 방지
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
# 멀티턴: 검증 이력을 누적 저장 [{manuscript, report, feedbacks, timestamp}, ...]
if "history" not in st.session_state:
    st.session_state.history = []

# ─────────────────────────────────────────────
# 3. 기본 데이터
# ─────────────────────────────────────────────
DEFAULT_SETTING = """
                             사군자의 결성

묵향은 부교주 임명때 그의 독립호위대 4명을 만날 수  있었다. 그의 임명식에 
참가한 인물은 채 30명이  되지 않았다. 이때 묵향은 부교주임을 나타내는  살
아있는 듯한 룡이 그려진 작은 옥패를 받았다. 원래는  이때 교주가 주는 무기
도 받아야  하지만 아직 완성되지  않았기에 그건 묵혼검으로 대신했다.  그의 
호위들은 남자 3명에  여자 1명이었는데 묵향의 요구대로 마기를 풍기지  않는 
고수들이었다. 그걸로 봐서  이들은 정통 마공을 익힌 자들이 아닌  것만은 확
실했다. 아마도  살수나 첩자 계통의  여러 분야에서 일하던 인물들인  모양이
다. 교주는 그들을 옥련(玉蓮),  환수(幻壽), 마식(馬殖), 진춘(辰椿)이라 소
개했다. 하지만 묵향의  경우 그들의 무공 수위에는 별 관심이  없었기에 그들
을 이끌고 초옥으로 가면서 물었다.

"자네들의 명호는 있나?"

진춘이 모두를 대표해서 답했다.

"없습니다. 정식으로 활동하지 않았기에 그런 것은 없습니다."

"그럼 자네들 전직을 물어봐도 괜찮나?"

"예. 저와 옥련은 얼마전까지 비영대에 소속되어 있었습니다. 이제 은퇴한  것
이지요."

그러자 마식이 말을 이었다.

"속하는 호법원에서 일하고 있었습니다."

끝으로 환수가 말했다.

"속하는 흑살대 소속이었습니다."

환수의 말을 들은 묵향이 반가워했다.

"나도 흑살대 소속이었네. 반갑군.  같은 살수를 만나다니.... 그런데 그렇게 
이름을 부르는 것 보다는 좀 다르게 이름을 바꾸기로 하는게 어떻겠나?"

"명을 따르겠습니다."

"나는 자네들에게 강요할  생각은 없네. 그래도 4명이니 사군자(四君子)로 정
하는 게 어떻겠나? 매(梅), 난(蘭) 국(菊) 죽(竹)이라 하고 그에 맞는 이름은 
자네들이 정하게나."

"독립호위대의 명칭은 그들의 주인이 정하는 것이 관례입니다. 교주님의  호위
대 같은 경우 십혈룡(什血龍)이라 불리고 붉은 옷에 각자의  서열을 붉은 두건 
위에 써두고 있는 걸  아실 겁니다. 사군자라. 괜찮군요. 그런데 너무  마교같
지 않은 기분이 드는데요?"

"괜찮아. 아주 괜찮은 이름이라구.  딴 녀석이 시비를 걸면 나한테 끌고  오게
나. 껍질을 벗겨놓을테니. 각자의 명칭은 어떻게 정하는게 좋을까?"

그러자 유일한 여자인 옥련이 말했다.

"소녀는난을 하겠습니다."

"그거 괜찮군."

묵향이 찬성하자 냉큼 마식이 말을 이었다.

"그럼 속하는 죽을 하죠. 나머지는 너무 남자같지 않아서...."

그러자 이에 질세라 진춘이 말을 이었다.

"속하는 매를 하겠습니다. 나무라서 그래도 국보다는 나을 것 같군요."

묵향은 환수를 보며 말했다.

"자네가 국이라도 상관 없겠나?"

"저는 아무래도 괜찮습니다."

"그럼 모두 정해졌군.  나는 이제부터 집에 가서 무공연마나 할테니까  자네들
도 돌아가서 쉬게나.  호위따위는 필요없으니, 무공연마를 하든 술을  마시든, 
뭘하든 자네들 마음대로 하게나."

그러자 매가 말했다.

"그럴 수는 없습니다. 그래도 부교주님을 모시는 독립 호위들인데..."

"교내에서 무슨 일이 일어나겠나?  그럼 이렇게 하지. 내가 밖에 나갈때만  호
위해 주게나.  그리고 나한테 맡겨질  일이라면 대단한 고수들을 상대해야  할 
가능성도 크니  자네들도 열심히 수련을  쌓아 두는 것이 좋을거야.  처음으로 
맡은 부하들이 내 눈앞에서 죽는 걸 보고싶지는 않으니까."

"명심하겠습니다."

1개월 후  묵향은 사군자를 소환했다. 그들은  갑자기 무슨 일이 생겼나  하는 
궁금함을 약간 눈에 비치며 묵향에게 도착했다. 그들을 보고 묵향이 말했다.

"지금 생각해보니 잊은게 있어서 불렀어. 자네들의 무공이 어느정도인지  확인
을 해보고 싶네. 나를 따라 오게나."

묵향은 그들을 거느리고 넓직한 장소로 이동했다. 그곳에서 묵향은  한명씩 무
기를 들고 나서라고 지시했다. 그러자 처음 무기를 들고 나선 것은 매였다.

"속하는 도(刀)를 사용하겠습니다."

"자네가 가진  모든 기량을 펼치게. 암기도  상관없어. 어떤 수단을  사용해도 
좋으니 마음쓰지 말고 공격해 보게나."

그 다음  둘은 비무를 하기 시작했다.  매의 무공은 상당히 뛰어난  편이었다. 
하지만 독립호위대에 끼일 정도로 대단한 실력은 아니었다. 둘은  열심히 비무
를 했고 묵향은 매와 70초식을 겨룬 다음 말했다.

"매! 정말  제법이군. 하지만 아직 미숙한  점이 많구나. 자네의 실력은  이제 
알겠으니 이번에는 난의 실력을 알고싶군."

그러자 난이  나섰다. 그녀의 무공은  매보다는 좀 떨어졌지만 경공은  매보다 
약간 뛰어났다. 그녀는  정통 검법과 더불어 뛰어난 암기술을 지니고  있었다. 
그녀 다음으로  나선 사람은 죽이었다.  죽은 호법원 출신답게 사군자  중에서 
가장 뛰어난 무공을 가지고 있었다. 국은 흑살대 출신  답게 살기를 숨기는 실
력이나 은잠술(隱潛術)이나 살인에는  뛰어났지만 사군자 중에서는 무공이  가
장 약했다.  하지만 그의 원칙을  벗어난 살인검술은 상당한 경지에  올라있는 
것이었다.

비무를 마치고 잠시 생각해본 다음 묵향은 입을 열었다.

"자네들의 무공은 모두 거의 비슷한 수준이야. 하지만 그중에서  죽이 가장 뛰
어나니 자네가 수장(首長;우두머리)이 되게나."
"""

DEFAULT_MANUSCRIPT = """
교주 묵향은 허리춤에서 은빛이 찬란한 롱소드를 뽑아들었다.
그의 곁에는 사군자인 매, 난, 국, 후덕죽 4명의 독립호위대가 대기하고 있었다.
묵향은 부상당한 천지문의 제자에게 100달러를 건네며 말했다.
"파이어볼 주문을 외우기 전에 순순히 내 질문에 답하는 것이 좋을 것이다."
"""

if st.session_state.setting_text == "작품의 기본 설정(Lore)을 입력하세요.":
    st.session_state.setting_text = DEFAULT_SETTING

# ─────────────────────────────────────────────
# 4. UI 구성
# ─────────────────────────────────────────────
st.set_page_config(page_title="LoreKeeper - 소설 설정 검증 AI Agent", layout="wide")
st.title("🗡️ LoreKeeper: 소설 설정 검증 AI Agent")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. 설정집 (RAG Base)")
    setting_input = st.text_area(
        "작품의 기본 설정(Lore)을 입력하세요.",
        height=300,
        value=st.session_state.setting_text
    )

    if st.button("설정집 DB 적용(초기화)"):
        st.session_state.setting_text = setting_input
        st.session_state.retriever = init_rag_db(setting_input)
        if st.session_state.retriever:
            # 설정집이 바뀌면 그래프도 새로 빌드 (retriever 교체 반영)
            st.session_state.app_graph = build_graph(st.session_state.retriever, llm)
            st.success("설정집이 DB에 성공적으로 반영되었습니다!")

    st.subheader("2. 검토할 원고")
    manuscript_text = st.text_area(
        "새로 작성한 소설 원고를 입력하세요.",
        height=150,
        value=DEFAULT_MANUSCRIPT
    )

    submit_btn = st.button("설정 검증 시작", type="primary")

with col2:
    st.subheader("3. 검증 리포트")

    if submit_btn:
        if not manuscript_text.strip():
            st.warning("⚠️ 검토할 원고 내용이 비어 있습니다. 텍스트 창에 소설 원고를 입력해 주세요.")
            st.stop()

        if st.session_state.retriever is None:
            st.error("🚨 설정집 DB가 생성되지 않았습니다. '설정집 DB 적용' 버튼을 먼저 눌러주세요.")
            st.stop()

        # 그래프가 아직 없으면 최초 한 번 생성
        if st.session_state.app_graph is None:
            st.session_state.app_graph = build_graph(st.session_state.retriever, llm)

        with st.spinner("Agent들이 설정집을 샅샅이 뒤적이며 회의 중입니다..."):
            try:
                result = run_graph(
                    app_graph=st.session_state.app_graph,
                    manuscript=manuscript_text,
                    setting_text=setting_input,
                    thread_id=st.session_state.thread_id,
                )
                st.session_state.last_result = result

                # 멀티턴: 검증 결과를 이력에 누적 저장
                st.session_state.history.append({
                    "turn": len(st.session_state.history) + 1,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "manuscript": manuscript_text.strip()[:80] + ("..." if len(manuscript_text.strip()) > 80 else ""),
                    "result": result,
                })

            except Exception as e:
                st.error("🚨 AI 모델 호출 중 오류가 발생했습니다. 네트워크 연결 상태나 API Key를 확인해 주세요.")
                st.info(f"상세 에러 내용: {str(e)}")
                st.stop()

    # ── 최신 검증 결과 출력 ──
    if "last_result" in st.session_state:
        result = st.session_state.last_result
        st.success("검증 완료!")

        st.markdown("### 📝 최종 수정 권고안")
        st.write(result.get("final_report", "리포트 생성 오류"))

        st.markdown("---")
        st.markdown("### 🔍 Agent별 상세 피드백 데이터")

        feedbacks = result.get("feedbacks", [])

        unique_feedbacks = deduplicate_feedbacks(feedbacks)

        for fb in unique_feedbacks:
            icon = {
                "Character": "👤",
                "Plot": "🗺️",
                "Information": "⚔️",
                "Spelling": "📝",
            }.get(fb.agent_name, "🤖")
            if fb.has_error:
                for detail in fb.error_detail:
                    if detail.strip():
                        st.error(f"{icon} **[{fb.agent_name} Agent]** {detail}")
            else:
                st.success(f"{icon} **[{fb.agent_name} Agent]** 검토 완료: 특이사항 없음 쾌적!")

    # ── 멀티턴: 이전 검증 이력 표시 ──
    if len(st.session_state.history) > 1:
        st.markdown("---")
        st.markdown("### 🕐 이전 검증 이력")
        st.caption(f"총 {len(st.session_state.history)}회 검증 수행 (같은 thread_id로 맥락 유지 중)")

        # 최신 검증(마지막)을 제외한 이전 이력을 역순으로 표시
        for entry in reversed(st.session_state.history[:-1]):
            with st.expander(f"[{entry['turn']}회차 - {entry['timestamp']}] {entry['manuscript']}"):
                prev_result = entry["result"]
                st.markdown("**📝 수정 권고안**")
                st.write(prev_result.get("final_report", ""))

                prev_feedbacks = prev_result.get("feedbacks", [])
                if prev_feedbacks:
                    st.markdown("**🔍 Agent 피드백**")
                    for fb in prev_feedbacks:
                        icon = {"Character": "👤", "Plot": "🗺️", "Information": "⚔️", "Spelling": "📝"}.get(fb.agent_name, "🤖")
                        if fb.has_error:
                            for detail in fb.error_detail:
                                if detail.strip():
                                    st.error(f"{icon} **[{fb.agent_name}]** {detail}")
                        else:
                            st.success(f"{icon} **[{fb.agent_name}]** 이상 없음")

        # 이력 초기화 버튼
        if st.button("🗑️ 검증 이력 초기화"):
            st.session_state.history = []
            st.session_state.pop("last_result", None)
            # thread_id 재발급 → MemorySaver 맥락도 초기화
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()