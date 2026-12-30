from dataclasses import dataclass

DISCOVERY_PRIORITY = [
    "business_activity",
    "license_requirement",
    "jurisdiction",
    "budget",
    "incorporation_location",
    "expected_start_timeline",
]


DISCOVERY_QUESTIONS = {
    "business_activity": ("What kind of business are you planning to start in Dubai?"),
    "license_requirement": (
        "Are you looking for a particular type of business licence, "
        "or would you like help understanding which one fits?"
    ),
    "jurisdiction": (
        "Have you considered setting up in the mainland or a free zone, "
        "or are you still exploring the options?"
    ),
    "budget": ("Have you set a budget for the setup, or are you still exploring the costs?"),
    "incorporation_location": ("Do you have a preferred location or free zone in mind?"),
    "expected_start_timeline": ("When are you hoping to get your business up and running?"),
}


@dataclass(frozen=True)
class DiscoveryDecision:
    next_topic: str | None
    question: str | None


class DiscoveryDecisionEngine:
    def choose_next_question(
        self,
        qualifications: dict[str, str | None],
    ) -> DiscoveryDecision:

        for topic in DISCOVERY_PRIORITY:
            value = qualifications.get(topic)

            if not value or not str(value).strip():
                return DiscoveryDecision(
                    next_topic=topic,
                    question=DISCOVERY_QUESTIONS[topic],
                )

        return DiscoveryDecision(
            next_topic=None,
            question=None,
        )
