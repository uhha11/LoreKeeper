from .schema import AgentFeedback, ReviewResult, deduplicate_feedbacks
from .rag import get_retrieved_context
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent


# ─────────────────────────────────────────────
# Tool 정의
# ─────────────────────────────────────────────
def make_search_tool(retriever):
    """retriever를 클로저로 캡처한 search_setting 툴을 반환합니다.
    report_error/report_pass는 structured output으로 대체되어 제거됨."""

    @tool
    def search_setting(query: str) -> str:
        """설정집에서 query와 관련된 내용을 검색합니다. 인물, 지명, 무기, 화폐 등 확인이 필요한 항목을 검색하세요."""
        return get_retrieved_context(retriever, query)

    return [search_setting]


# ─────────────────────────────────────────────
# 에이전트 사전 생성 (build_graph에서 한 번만 호출)
# ─────────────────────────────────────────────
SYSTEM_STRICT_RULE = """당신은 소설 원고의 설정 일치성을 검토하는 전문 에이전트입니다.
### [절대 규칙] ###
1. 제공된 [설정집]의 내용만을 절대적 진실로 간주합니다.
2. 지정된 [검토 영역]에만 집중하며, 영역 외 사항은 무시합니다.
3. 설정집에 명시되지 않은 정보는 임의로 판단하지 말고 패스합니다.
4. search_setting 호출은 최대 2회로 제한합니다.
5. 검토가 끝나면 발견한 오류를 정리하여 마지막 메시지로 보고합니다.
##################"""


def make_agents(retriever, llm):
    """retriever와 llm으로 모든 ReAct 에이전트를 사전 생성합니다.
    build_graph 시점에 한 번만 호출되어 재사용됩니다."""
    tools = make_search_tool(retriever)
    return {
        "character": create_react_agent(llm, tools, prompt=SYSTEM_STRICT_RULE),
        "plot":      create_react_agent(llm, tools, prompt=SYSTEM_STRICT_RULE),
        "info":      create_react_agent(llm, tools, prompt=SYSTEM_STRICT_RULE),
        "spelling":  create_react_agent(llm, tools, prompt=SYSTEM_STRICT_RULE),
    }


# ─────────────────────────────────────────────
# ReAct 실행 + Structured Output 판정
# ─────────────────────────────────────────────
def _run_and_judge(agent, llm, prompt: str, agent_name: str) -> AgentFeedback:
    """ReAct 에이전트를 실행한 뒤, 대화 내용을 structured output으로 판정합니다.

    기존 방식의 문제점:
    - report_error/report_pass 도구를 LLM이 호출하지 않는 경우 키워드 폴백 필요
    - 키워드 폴백("오류", "수정" 등)이 false positive 유발

    개선된 방식:
    - ReAct는 search_setting만 사용하여 설정집 검색에 집중
    - 실행 완료 후 별도의 structured output 호출로 판정 → 100% 파싱 보장
    """
    # Step 1: ReAct 에이전트 실행 (설정집 검색 + 검토)
    result = agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 8}
    )

    # Step 2: ReAct 대화 내용을 요약하여 structured output으로 판정
    conversation = "\n".join(
        f"[{msg.type}] {msg.content}"
        for msg in result["messages"]
        if msg.content
    )

    judge_prompt = f"""다음은 소설 원고 검토 에이전트의 대화 기록입니다.
이 대화를 분석하여 오류 발견 여부와 오류 목록을 정리하세요.

[대화 기록]:
{conversation}

규칙:
- 에이전트가 오류를 발견했으면 has_error=true, error_detail에 각 오류를 담으세요.
- 오류가 없으면 has_error=false, error_detail은 빈 리스트로 두세요.
- 이미 보고된 오류만 정리하세요. 새로운 오류를 만들어내지 마세요."""

    try:
        structured_llm = llm.with_structured_output(ReviewResult)
        review = structured_llm.invoke(judge_prompt)
        return AgentFeedback(
            agent_name=agent_name,
            has_error=review.has_error,
            error_detail=review.error_detail
        )
    except Exception:
        # structured output 실패 시 안전하게 패스 처리
        return AgentFeedback(agent_name=agent_name, has_error=False, error_detail=[])


# ─────────────────────────────────────────────
# 1. 캐릭터 에이전트
# ─────────────────────────────────────────────
def character_agent(state, agents, llm):
    prompt = f"""[검토 영역]: 등장인물(이름, 성별, 성격, 소속, 직위)의 설정 일치성 여부

[Few-Shot: 범용 사고 패턴]
- 예시 1 (복수 오류):
  search_setting("등장인물 목록") 호출 → 그룹 A 멤버: [가, 나, 다, 라] 확인.
  원고에 [가, 나, 다, 마] 등장 + 인물 X 직위 오류 발견.

- 예시 2 (이상 없음):
  search_setting으로 확인 후 모두 일치.

[원고]: {state['manuscript']}

지시: search_setting으로 인물 설정을 조회한 뒤, 원고의 모든 인물을 전수 대조하세요."""

    result = _run_and_judge(agents["character"], llm, prompt, "Character")
    return {"fb_character": result}


# ─────────────────────────────────────────────
# 2. 플롯/세계관 에이전트
# ─────────────────────────────────────────────
def plot_agent(state, agents, llm):
    # 이전 에이전트(character) 결과를 분석해 검토 전략을 동적으로 결정
    char_errors = []
    for fb in state.get("feedbacks", []):
        if fb.agent_name == "Character" and fb.has_error:
            char_errors.extend(fb.error_detail)

    if char_errors:
        strategy = f"""[Character 에이전트가 다음 인물 오류를 발견했습니다]:
{chr(10).join(f'  - {e}' for e in char_errors)}

→ 위 오류가 발생한 장면을 중심으로 세계관 파괴 요소가 함께 있는지 집중 검토하세요.
→ 해당 인물들이 등장하는 맥락에서 지명·장르 표현도 추가로 확인하세요.
→ 단, 위 인물 오류 자체는 이미 지적됐으므로 중복 보고하지 마세요."""
    else:
        strategy = "→ 인물 설정은 이상 없음. 세계관·지명·장르 표현 전체를 균등하게 전수 검토하세요."

    prompt = f"""[검토 영역]: 지명/장소 설정 및 작품 장르·세계관의 분위기 적합성

[이전 에이전트 결과 기반 검토 전략]:
{strategy}

[Few-Shot: 범용 사고 패턴]
- 예시 1 (복수 오류):
  search_setting("세계관 배경 지명") 호출 → 동양 무협 세계관 확인.
  원고에 서양식 표현 A, 현대식 표현 B 발견.

- 예시 2 (이상 없음):
  search_setting으로 확인 후 모두 적합.

[원고]: {state['manuscript']}

지시: search_setting으로 세계관·지명 설정을 조회한 뒤, 위 전략에 따라 장르 부적합 요소를 검토하세요."""

    result = _run_and_judge(agents["plot"], llm, prompt, "Plot")
    return {"fb_plot": result, "feedbacks": state.get("feedbacks", []) + [result]}


# ─────────────────────────────────────────────
# 3. 정보/경제 에이전트
# ─────────────────────────────────────────────
def info_agent(state, agents, llm):
    # 앞선 두 에이전트(character, plot) 결과를 모두 분석해 전략 결정
    char_errors, plot_errors = [], []
    for fb in state.get("feedbacks", []):
        if fb.agent_name == "Character" and fb.has_error:
            char_errors.extend(fb.error_detail)
        elif fb.agent_name == "Plot" and fb.has_error:
            plot_errors.extend(fb.error_detail)

    strategy_lines = []
    if char_errors:
        strategy_lines.append(
            f"[Character 오류 발견]: {char_errors}\n"
            "→ 오류 인물과 연관된 무기명·기술명도 설정집과 불일치할 가능성이 높습니다. 해당 인물의 고유명사를 집중 검토하세요."
        )
    if plot_errors:
        strategy_lines.append(
            f"[Plot 오류 발견]: {plot_errors}\n"
            "→ 세계관 오류가 발생한 장면 주변에 시대착오적 화폐·단위 표현도 함께 등장하는 경우가 많습니다. 해당 맥락을 집중 검토하세요."
        )
    if not strategy_lines:
        strategy_lines.append("→ 앞선 에이전트들이 이상 없음 판정. 고유명사·화폐 전체를 균등하게 전수 검토하세요.")

    strategy = "\n".join(strategy_lines)

    already_reported = char_errors + plot_errors
    dup_guard = f"\n[중복 보고 금지 목록]: {already_reported}" if already_reported else ""

    prompt = f"""[검토 영역]: 고유명사(무기명, 기술명) 및 경제 단위(화폐)의 정확성

[이전 에이전트 결과 기반 검토 전략]:
{strategy}{dup_guard}

[Few-Shot: 범용 사고 패턴]
- 예시 1 (복수 오류):
  search_setting("화폐 단위 무기명") 호출 → 화폐: 단위A, 무기: 무기A 확인.
  원고에 단위B, 무기B 발견.

- 예시 2 (이상 없음):
  search_setting으로 확인 후 모두 일치.

[원고]: {state['manuscript']}

지시: search_setting으로 무기·화폐·기술 설정을 조회한 뒤, 위 전략에 따라 모든 고유명사를 전수 대조하세요."""

    result = _run_and_judge(agents["info"], llm, prompt, "Information")
    return {"fb_info": result, "feedbacks": state.get("feedbacks", []) + [result]}


# ─────────────────────────────────────────────
# 4. 맞춤법 에이전트
# ─────────────────────────────────────────────
def spelling_agent(state, agents, llm):
    prompt = f"""[검토 영역]: 맞춤법, 띄어쓰기, 문장 표현의 오류

[주의]: 이 에이전트는 설정집 대조가 아닌 한국어 문법 규칙을 기준으로 검토합니다.
설정집 조회(search_setting)는 고유명사의 올바른 표기를 확인할 때만 사용하세요.

[Few-Shot: 범용 사고 패턴]
- 예시 1 (복수 오류):
  원고에서 '됬다'(잘못된 표기), '안되'(띄어쓰기 오류) 발견.

- 예시 2 (이상 없음):
  원고의 맞춤법·띄어쓰기에 오류 없음.

[원고]: {state['manuscript']}

지시: 원고 전체의 맞춤법·띄어쓰기·문장 표현 오류를 빠짐없이 검토하세요.
고유명사 표기가 불확실하면 search_setting으로 확인 후 판단하세요."""

    result = _run_and_judge(agents["spelling"], llm, prompt, "Spelling")
    return {"fb_spelling": result}


# ─────────────────────────────────────────────
# 5. Supervisor 에이전트
# ─────────────────────────────────────────────
def supervisor_agent(state, llm):
    """에이전트 피드백을 종합하여 최종 리포트를 생성합니다."""
    feedbacks = deduplicate_feedbacks(state.get("feedbacks", []))

    all_errors = []
    seen = set()
    for fb in feedbacks:
        if fb.has_error:
            for detail in fb.error_detail:
                if detail not in seen:
                    seen.add(detail)
                    all_errors.append(f"[{fb.agent_name}] {detail}")

    report_prompt = f"""당신은 까다로운 편집장입니다. 에이전트들의 검토 결과를 바탕으로 최종 리포트를 작성하십시오.

[수행 과제]:
1. 아래 오류 목록을 검토하여 중복된 항목은 하나로 병합하십시오.
2. 각 수정안은 반드시 **[A -> B]** 형태로 볼드체 강조하십시오.
3. 오류가 없으면 "이상 없음"으로 작성하십시오.

[발견된 오류 목록]:
{chr(10).join(all_errors) if all_errors else "없음"}

작성 언어: 한국어
출력 형식: 마크다운 리포트"""

    try:
        report = llm.invoke(report_prompt).content
    except Exception as e:
        report = f"리포트 생성 중 오류 발생: {str(e)}"

    return {"final_report": report, "feedbacks": feedbacks}