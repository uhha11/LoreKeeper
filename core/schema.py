from pydantic import BaseModel, Field
from typing import List


class ReviewResult(BaseModel):
    """ReAct 에이전트 실행 후 LLM이 structured output으로 반환하는 검토 결과."""
    has_error: bool = Field(description="오류 발견 여부")
    error_detail: List[str] = Field(
        default_factory=list,
        description="발견된 오류 목록. 오류가 없으면 빈 리스트."
    )


class AgentFeedback(BaseModel):
    agent_name: str = Field(description="검토를 수행한 에이전트명")
    has_error: bool = Field(description="오류 발견 여부")
    error_detail: List[str] = Field(
        default_factory=list,
        description="발견된 오류 목록. 오류가 없으면 빈 리스트."
    )


def deduplicate_feedbacks(feedbacks: List[AgentFeedback]) -> List[AgentFeedback]:
    """에이전트 피드백 목록에서 중복 항목을 제거합니다."""
    unique = []
    seen = set()
    for fb in feedbacks:
        key = f"{fb.agent_name}_{str(fb.error_detail)}"
        if key not in seen:
            seen.add(key)
            unique.append(fb)
    return unique