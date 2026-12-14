from typing import List, Optional

from pydantic import BaseModel


class AskReq(BaseModel):
    question: str
    k: Optional[int] = None
    max_tokens: int = -1
    temperature: float = 0.2

    min_score: float = 0.0
    sources: Optional[List[str]] = None

    answer_style: str = "default"
    think: bool = False

    history: Optional[List[dict]] = None


class AskResp(BaseModel):
    answer: str
    sources: List[dict]


class SummarizeReq(BaseModel):
    source: str
    max_tokens: int = -1
    temperature: float = 0.2
    think: bool = False