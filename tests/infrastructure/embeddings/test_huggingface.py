
import numpy as np
import pytest

from unittest.mock import MagicMock, patch

from sales_assistant.infrastructure.embeddings.huggingface import (
    HuggingFaceEmbeddingProvider,
)


@pytest.fixture
def provider():
    return HuggingFaceEmbeddingProvider()


def test_empty_input_returns_empty_list(provider):
    assert provider.embed_texts([]) == []


def test_empty_string_is_rejected(provider):
    with pytest.raises(ValueError):
        provider.embed_texts([""])


@patch(
    "sales_assistant.infrastructure.embeddings.huggingface."
    "SentenceTransformer"
)
def test_model_loads_with_configured_settings(mock_model_class, provider):

    mock_model = MagicMock()
    mock_model.get_sentence_embedding_dimension.return_value = 384

    mock_model_class.return_value = mock_model

    # Accessing the cached property loads the model.
    model = provider.model

    assert model is mock_model

    mock_model_class.assert_called_once_with(
        provider.model_name,
        device=provider.device,
    )


@patch(
    "sales_assistant.infrastructure.embeddings.huggingface."
    "SentenceTransformer"
)
def test_embed_texts_returns_384_dimensional_vectors(
    mock_model_class,
    provider,
):

    mock_model = MagicMock()
    mock_model.get_sentence_embedding_dimension.return_value = 384

    mock_model.encode.return_value = np.ones(
        (2, 384),
        dtype=np.float32,
    )

    mock_model_class.return_value = mock_model

    embeddings = provider.embed_texts([
        "Dubai Mainland company formation",
        "Business licensing requirements",
    ])

    assert len(embeddings) == 2
    assert len(embeddings[0]) == 384
    assert len(embeddings[1]) == 384

    mock_model.encode.assert_called_once()


@patch(
    "sales_assistant.infrastructure.embeddings.huggingface."
    "SentenceTransformer"
)
def test_dimension_mismatch_raises_error(
    mock_model_class,
    provider,
):

    mock_model = MagicMock()
    mock_model.get_sentence_embedding_dimension.return_value = 768

    mock_model_class.return_value = mock_model

    with pytest.raises(ValueError, match="dimension mismatch"):
        provider.model


@patch(
    "sales_assistant.infrastructure.embeddings.huggingface."
    "SentenceTransformer"
)
def test_invalid_embedding_values_are_rejected(
    mock_model_class,
    provider,
):

    mock_model = MagicMock()
    mock_model.get_sentence_embedding_dimension.return_value = 384

    invalid_embeddings = np.ones((1, 384), dtype=np.float32)
    invalid_embeddings[0][0] = np.nan

    mock_model.encode.return_value = invalid_embeddings
    mock_model_class.return_value = mock_model

    with pytest.raises(ValueError, match="invalid values"):
        provider.embed_texts(["Dubai business setup"])
