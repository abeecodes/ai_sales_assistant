
from __future__ import annotations

from functools import cached_property

import numpy as np
from sentence_transformers import SentenceTransformer

from sales_assistant.core.config import settings


class HuggingFaceEmbeddingProvider:
    """
    Generates text embeddings using a local Sentence Transformer model.

    Model inference happens locally. No Hugging Face API token
    is required for public models.
    """

    def __init__(self) -> None:
        self.model_name = settings.embedding_model
        self.device = settings.embedding_device
        self.batch_size = settings.embedding_batch_size
        self.dimensions = settings.embedding_dimensions

    @cached_property
    def model(self) -> SentenceTransformer:
        """Load the model once and reuse it."""

        model = SentenceTransformer(
            self.model_name,
            device=self.device,
        )

        actual_dimensions = model.get_sentence_embedding_dimension()

        if actual_dimensions != self.dimensions:
            raise ValueError(
                f"Embedding dimension mismatch. "
                f"Expected {self.dimensions}, "
                f"got {actual_dimensions}."
            )

        return model

    def embed_texts(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """
        Generate normalized embeddings for multiple texts.

        Returns a list of vectors, each containing the configured
        number of dimensions.
        """

        if not texts:
            return []

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError(
                "All input texts must be non-empty strings."
            )

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.shape != (len(texts), self.dimensions):
            raise ValueError(
                f"Unexpected embedding shape: {embeddings.shape}. "
                f"Expected ({len(texts)}, {self.dimensions})."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError("Generated embeddings contain invalid values.")

        return embeddings.tolist()

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding for a single text."""

        return self.embed_texts([text])[0]
