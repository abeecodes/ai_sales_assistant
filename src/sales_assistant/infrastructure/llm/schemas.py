from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class LLMRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1)

    model: str | None = None

    temperature: float = Field(default=0.2, ge=0.0, le=2.0)

    max_tokens: int = Field(default=1024, ge=1)

    top_p: float = Field(default=1.0, gt=0.0, le=1.0)


class LLMResponse(BaseModel):
    content: str

    provider: str
    model: str

    finish_reason: str | None = None

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    request_id: str | None = None
