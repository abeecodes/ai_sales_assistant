
import re
from urllib.parse import urlparse

from sales_assistant.modules.ingestion.metadata_schema import (
    BusinessMetadata,
    PageMetadata,
)


class BusinessMetadataExtractor:
    """
    Conservative rule-based metadata extraction.

    Uses page URL, title, headings and content.
    Does not use an LLM or external services.
    """

    EXTRACTOR_VERSION = "1.0.0"

    TOPIC_RULES = {
        "business_setup": [
            "business setup",
            "company formation",
            "start a business",
            "business registration",
            "incorporation",
        ],
        "licensing": [
            "business license",
            "trade license",
            "professional license",
            "commercial license",
            "licensing",
        ],
        "jurisdiction_comparison": [
            "mainland vs free zone",
            "mainland versus free zone",
            "compare jurisdictions",
            "jurisdiction comparison",
        ],
        "cost_and_fees": [
            "cost",
            "fees",
            "pricing",
            "package price",
            "setup cost",
        ],
        "document_requirements": [
            "required documents",
            "documents required",
            "documentation",
            "passport copy",
        ],
        "visa_and_immigration": [
            "residence visa",
            "investor visa",
            "employment visa",
            "visa services",
            "immigration",
        ],
        "business_activity": [
            "business activity",
            "permitted activities",
            "activity selection",
        ],
        "setup_process": [
            "setup process",
            "registration process",
            "step by step",
            "how to set up",
        ],
        "government_approvals": [
            "government approval",
            "external approval",
            "regulatory approval",
        ],
        "taxation": [
            "corporate tax",
            "vat",
            "tax registration",
            "taxation",
        ],
        "banking": [
            "corporate bank account",
            "business banking",
            "bank account opening",
        ],
    }

    LICENSE_RULES = {
        "commercial": [
            "commercial license",
            "trading license",
            "general trading",
        ],
        "professional": [
            "professional license",
            "professional services",
            "consultancy license",
        ],
        "industrial": [
            "industrial license",
            "manufacturing license",
        ],
        "tourism": [
            "tourism license",
            "tourism activities",
        ],
        "freelance": [
            "freelance permit",
            "freelance license",
        ],
    }

    JURISDICTION_RULES = {
        "mainland": [
            "uae mainland",
            "dubai mainland",
            "mainland company",
            "mainland license",
        ],
        "free_zone": [
            "free zone",
            "freezone",
            "free-zone",
        ],
        "offshore": [
            "offshore company",
            "offshore incorporation",
            "offshore jurisdiction",
        ],
    }

    def extract(
        self,
        *,
        source_url: str,
        title: str,
        headings: list[str],
        content: str,
    ) -> PageMetadata:

        combined_text = " ".join(
            [
                source_url,
                title,
                " ".join(headings),
                content,
            ]
        ).lower()

        normalized_text = re.sub(
            r"\s+",
            " ",
            combined_text,
        )

        mentioned = self._find_matches(
            normalized_text,
            self.JURISDICTION_RULES,
        )

        topics = self._find_matches(
            normalized_text,
            self.TOPIC_RULES,
        )

        license_types = self._find_matches(
            normalized_text,
            self.LICENSE_RULES,
        )

        jurisdiction = self._classify_applicable_jurisdiction(
            normalized_text,
            mentioned,
        )

        content_type = self._classify_content_type(
            source_url,
            title,
            headings,
        )

        metadata = BusinessMetadata(
            jurisdiction=jurisdiction,
            jurisdictions_mentioned=mentioned,
            topic=topics,
            license_type=license_types,
            content_type=content_type,
        )

        return PageMetadata(
            business_metadata=metadata,
        )

    @staticmethod
    def _find_matches(
        text: str,
        rules: dict,
    ) -> list[str]:

        matches = []

        for category, phrases in rules.items():
            if any(phrase in text for phrase in phrases):
                matches.append(category)

        return matches

    @staticmethod
    def _classify_applicable_jurisdiction(
        text: str,
        mentioned: list[str],
    ) -> list[str]:

        # Comparison pages should not be assigned to
        # a single applicable jurisdiction.
        comparison_terms = [
            "versus",
            " vs ",
            "comparison",
            "compare",
            "difference between",
        ]

        if any(term in text for term in comparison_terms):
            return []

        # Only classify when exactly one jurisdiction
        # is mentioned. Multiple mentions are ambiguous.
        if len(mentioned) == 1:
            return mentioned

        return []

    @staticmethod
    def _classify_content_type(
        source_url: str,
        title: str,
        headings: list[str],
    ) -> str:

        text = " ".join(
            [source_url, title, " ".join(headings)]
        ).lower()

        parsed_url = urlparse(source_url)
        path = parsed_url.path.lower()

        if "/faq" in path or "frequently asked questions" in text:
            return "faq"

        if "/services" in path or "our services" in text:
            return "service"

        if any(
            term in path
            for term in ["/blog", "/news", "/articles"]
        ):
            return "blog"

        if any(
            term in text
            for term in [
                "guide",
                "complete guide",
                "step-by-step guide",
            ]
        ):
            return "guide"

        if any(
            term in text
            for term in [
                "law",
                "regulation",
                "decree",
                "official resolution",
            ]
        ):
            return "regulation"

        return "other"
