from types import SimpleNamespace

import pytest

from sales_assistant.modules.conversation.qualification_resolver import (
    QualificationResolver,
)
from sales_assistant.modules.conversation.schemas import QualificationData


class MockExistingQualification:
    def __init__(
        self,
        value,
        status="provided",
    ):
        self.value = value
        self.status = status


@pytest.fixture
def resolver():
    return QualificationResolver()


def test_accepts_new_qualification(resolver):
    incoming = QualificationData(
        topic="budget",
        value="AED 30000",
        status="provided",
    )

    result = resolver.resolve(None, incoming)

    assert result == incoming


def test_ignores_different_value_without_correction(resolver):
    existing = MockExistingQualification("AED 30000")

    incoming = QualificationData(
        topic="budget",
        value="AED 50000",
        status="provided",
    )

    result = resolver.resolve(existing, incoming)

    assert result is None


def test_accepts_explicit_correction(resolver):
    existing = MockExistingQualification("AED 30000")

    incoming = QualificationData(
        topic="budget",
        value="AED 50000",
        status="provided",
        is_correction=True,
    )

    result = resolver.resolve(existing, incoming)

    assert result is not None
    assert result.value == "AED 50000"


def test_preserves_confirmed_status_for_same_value(resolver):
    existing = MockExistingQualification(
        "AED 30000",
        status="confirmed",
    )

    incoming = QualificationData(
        topic="budget",
        value="AED 30000",
        status="provided",
    )

    result = resolver.resolve(existing, incoming)

    assert result is not None
    assert result.status == "confirmed"


def test_allows_correction_of_confirmed_value(resolver):
    existing = MockExistingQualification(
        "AED 30000",
        status="confirmed",
    )

    incoming = QualificationData(
        topic="budget",
        value="AED 50000",
        status="provided",
        is_correction=True,
    )

    result = resolver.resolve(existing, incoming)

    assert result is not None
    assert result.value == "AED 50000"


def test_ignores_unclear_information_over_provided_value(resolver):
    existing = MockExistingQualification("AED 30000")

    incoming = QualificationData(
        topic="budget",
        value="Maybe AED 50000",
        status="unclear",
    )

    result = resolver.resolve(existing, incoming)

    assert result is None


def test_accepts_clear_value_over_unclear_existing_value(resolver):
    existing = MockExistingQualification(
        "Somewhere in Dubai",
        status="unclear",
    )

    incoming = QualificationData(
        topic="incorporation_location",
        value="Dubai Internet City",
        status="provided",
    )

    result = resolver.resolve(existing, incoming)

    assert result is not None
    assert result.value == "Dubai Internet City"


def test_rejects_low_confidence_qualification():
    resolver = QualificationResolver()

    incoming = QualificationData(
        topic="budget",
        value="AED 50000",
        status="provided",
        confidence_score=0.45,
    )

    result = resolver.resolve(
        existing=None,
        incoming=incoming,
    )

    assert result is None


def test_accepts_qualification_at_minimum_confidence():
    resolver = QualificationResolver()

    incoming = QualificationData(
        topic="budget",
        value="AED 50000",
        status="provided",
        confidence_score=0.70,
    )

    result = resolver.resolve(
        existing=None,
        incoming=incoming,
    )

    assert result is not None
    assert result.value == "AED 50000"


def test_rejects_low_confidence_correction():
    resolver = QualificationResolver()

    existing = SimpleNamespace(
        value="AED 50000",
        status="provided",
    )

    incoming = QualificationData(
        topic="budget",
        value="AED 100000",
        status="provided",
        confidence_score=0.80,
        is_correction=True,
    )

    result = resolver.resolve(
        existing=existing,
        incoming=incoming,
    )

    assert result is None


def test_accepts_correction_at_minimum_confidence():
    resolver = QualificationResolver()

    existing = SimpleNamespace(
        value="AED 50000",
        status="provided",
    )

    incoming = QualificationData(
        topic="budget",
        value="AED 100000",
        status="provided",
        confidence_score=0.85,
        is_correction=True,
    )

    result = resolver.resolve(
        existing=existing,
        incoming=incoming,
    )

    assert result is not None
    assert result.value == "AED 100000"


def test_low_confidence_cannot_replace_confirmed_qualification():
    resolver = QualificationResolver()

    existing = SimpleNamespace(
        value="AED 50000",
        status="confirmed",
    )

    incoming = QualificationData(
        topic="budget",
        value="AED 100000",
        status="provided",
        confidence_score=0.60,
        is_correction=True,
    )

    result = resolver.resolve(
        existing=existing,
        incoming=incoming,
    )

    assert result is None
