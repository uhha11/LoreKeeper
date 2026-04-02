from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from core.agents import (
    character_agent, plot_agent, info_agent, spelling_agent,
    supervisor_agent, make_agents,
)
from core.schema import AgentFeedback


class GraphState(TypedDict):
    manuscript: str
    setting_text: str
    # 에이전트별 개별 피드백 키 — 병렬 실행 시 상태 충돌 방지
    fb_character: Optional[AgentFeedback]
    fb_spelling: Optional[AgentFeedback]
    fb_plot: Optional[AgentFeedback]
    fb_info: Optional[AgentFeedback]
    # supervisor가 합산한 최종 리스트
    feedbacks: List[AgentFeedback]
    final_report: str


def _merge_phase1(state):
    """Phase 1 (character + spelling) 병렬 완료 후 feedbacks를 합산하는 노드."""
    merged = []
    if state.get("fb_character"):
        merged.append(state["fb_character"])
    if state.get("fb_spelling"):
        merged.append(state["fb_spelling"])
    return {"feedbacks": merged}


def build_graph(retriever, llm):
    # 에이전트를 한 번만 생성하여 재사용
    agents = make_agents(retriever, llm)

    workflow = StateGraph(GraphState)

    # 노드 추가 — agents dict를 클로저로 캡처
    workflow.add_node("character",  lambda state: character_agent(state, agents, llm))
    workflow.add_node("spelling",   lambda state: spelling_agent(state, agents, llm))
    workflow.add_node("merge",      _merge_phase1)
    workflow.add_node("plot",       lambda state: plot_agent(state, agents, llm))
    workflow.add_node("info",       lambda state: info_agent(state, agents, llm))
    workflow.add_node("supervisor", lambda state: supervisor_agent(state, llm))

    # Phase 1: character + spelling 병렬 실행 (fan-out)
    workflow.set_entry_point("character")
    workflow.add_edge("__start__", "spelling")

    # Phase 1 → merge (fan-in): 둘 다 끝나야 merge 진행
    workflow.add_edge("character", "merge")
    workflow.add_edge("spelling",  "merge")

    # Phase 2: plot → info 순차 (character 결과 참조)
    workflow.add_edge("merge", "plot")
    workflow.add_edge("plot",  "info")

    # Phase 3: supervisor → END
    workflow.add_edge("info",       "supervisor")
    workflow.add_edge("supervisor", END)

    memory = MemorySaver()
    app_graph = workflow.compile(checkpointer=memory)
    return app_graph