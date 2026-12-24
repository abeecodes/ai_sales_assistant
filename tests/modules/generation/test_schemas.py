import pytest
from pydantic import ValidationError

from sales_assistant.modules.generation.schemas import (
    GenerationRequest,
)


def test_generation_request_defaults():

    request = GenerationRequest(
        query="What is mainland company formation?"
    )

    assert request.query == "What is mainland company formation?"
    assert request.top_k == 5
    assert request.min_similarity == 0.0
    assert request.retrieval_mode == "hybrid"
    assert request.temperature == 0.2
    assert request.max_tokens == 1024


def test_generation_request_to_retrieval_request():

    request = GenerationRequest(
        query="What is mainland company formation?",
        top_k=10,
        min_similarity=0.5,
        retrieval_mode="semantic",
    )

    retrieval_request = request.to_retrieval_request()

    assert retrieval_request.query == request.query
    assert retrieval_request.top_k == 10
    assert retrieval_request.min_similarity == 0.5
    assert retrieval_request.retrieval_mode == "semantic"


@pytest.mark.parametrize(
    "mode",
    ["semantic", "keyword", "hybrid"],
)
def test_generation_request_accepts_valid_retrieval_modes(mode):

    request = GenerationRequest(
        query="Explain mainland licensing",
        retrieval_mode=mode,
    )

    assert request.retrieval_mode == mode


def test_generation_request_rejects_invalid_retrieval_mode():

    with pytest.raises(ValidationError):
        GenerationRequest(
            query="Explain mainland licensing",
            retrieval_mode="invalid",
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("top_k", 0),
        ("top_k", 51),
        ("min_similarity", -1.1),
        ("min_similarity", 1.1),
        ("temperature", -0.1),
        ("temperature", 2.1),
        ("max_tokens", 0),
    ],
)
def test_generation_request_rejects_invalid_values(field, value):

    with pytest.raises(ValidationError):
        GenerationRequest(
            query="Test query",
            **{field: value},
        )


@pytest.mark.parametrize(
    "query",
    ["", " "],
)
def test_generation_request_rejects_empty_query(query):

    with pytest.raises(ValidationError):
        GenerationRequest(query=query)