from __future__ import annotations

from typing import Any

from sales_assistant.modules.conversation.schemas import QualificationData


class QualificationResolver:
    """
    Resolves extracted qualification information against existing records.

    Rejects low-confidence information and protects existing qualifications
    from unsupported changes.
    """

    MIN_CONFIDENCE = 0.70
    MIN_CORRECTION_CONFIDENCE = 0.85

    @staticmethod
    def _values_match(
        existing_value: Any,
        incoming_value: Any,
    ) -> bool:
        """Compare qualification values without changing their meaning."""
        if isinstance(existing_value, str) and isinstance(incoming_value, str):
            return existing_value.strip().casefold() == incoming_value.strip().casefold()

        return existing_value == incoming_value

    def resolve(
        self,
        existing: Any | None,
        incoming: QualificationData,
    ) -> QualificationData | None:
        """
        Decide whether incoming qualification data should be persisted.

        Returns:
            QualificationData: Accepted qualification.
            None: Rejected or ignored qualification.
        """

        # Reject invalid or insufficient confidence.
        if incoming.confidence_score < self.MIN_CONFIDENCE:
            return None

        # Explicit corrections require stronger confidence.
        if incoming.is_correction and incoming.confidence_score < self.MIN_CORRECTION_CONFIDENCE:
            return None

        # New qualification.
        if existing is None or existing.status == "missing":
            return incoming

        # Do not replace useful information with unclear information.
        if incoming.status == "unclear":
            if existing.status in {"provided", "confirmed"}:
                return None
            return incoming

        # A clear value can replace an unclear existing value.
        if existing.status == "unclear":
            return incoming

        values_match = self._values_match(
            existing.value,
            incoming.value,
        )

        # Preserve confirmed status when the value is unchanged.
        if values_match:
            if existing.status == "confirmed":
                return incoming.model_copy(update={"status": "confirmed"})
            return incoming

        # Different values require an explicit correction.
        if not incoming.is_correction:
            return None

        return incoming
