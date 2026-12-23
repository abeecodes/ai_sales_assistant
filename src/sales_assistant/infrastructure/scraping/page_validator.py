
from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.parse import urlsplit

from bs4 import BeautifulSoup


MIN_MEANINGFUL_CHARACTERS = 200
MIN_FORM_CONTROLS = 4
MAX_FORM_PAGE_INFO_CHARACTERS = 600

ARCHIVE_PATH_SEGMENTS = {
    "tag",
    "category",
    "author",
}

NOT_FOUND_INDICATORS = {
    "page not found",
    "the page you are looking for cannot be found",
    "this page could not be found",
    "404 not found",
    "oops! that page can't be found",
    "sorry, the page you requested was not found",
    "sorry, this page doesn't exist",
    "the page you are looking for does not exist",
}

FORM_INTENT_PHRASES = {
    "submit your application",
    "complete the form",
    "fill out the form",
    "application form",
    "request a quote",
    "submit your details",
    "enter your details",
    "enquiry form",
    "inquiry form",
    "contact form",
    "registration form",
    "booking form",
    "appointment form",
    "apply now",
    "submit application",
    "online application",
    "get a quote",
    "start your application",
    "complete your application",
}

INTERACTION_PAGE_TERMS = {
    "contact",
    "enquiry",
    "inquiry",
    "application",
    "request",
    "booking",
    "appointment",
    "register",
    "registration",
    "quote",
}


@dataclass(frozen=True)
class PageValidationResult:
    is_valid: bool
    rejection_reason: str | None
    is_archive_url: bool
    meaningful_character_count: int

    # Backward-compatible aliases for code using the newer names.
    @property
    def reason(self) -> str | None:
        return self.rejection_reason

    @property
    def is_archive(self) -> bool:
        return self.is_archive_url


def is_archive_url(url: str) -> bool:
    path = urlsplit(url).path.casefold()

    segments = {
        segment
        for segment in path.split("/")
        if segment
    }

    return bool(segments.intersection(ARCHIVE_PATH_SEGMENTS))


def _clean_text(value: str | None) -> str:
    if not value:
        return ""

    return re.sub(r"\s+", " ", value).strip()


def _extract_main_content(html: str) -> str:
    """
    Extract meaningful page content without counting:
    navigation, headers, footers, scripts or form controls.
    """
    soup = BeautifulSoup(html or "", "html.parser")

    for element in soup([
        "script",
        "style",
        "noscript",
        "svg",
        "nav",
        "footer",
        "header",
        "form",
        "button",
        "input",
        "select",
        "textarea",
    ]):
        element.decompose()

    for element in soup.select(
        ".cookie-banner, "
        ".cookie-notice, "
        ".site-navigation, "
        ".main-navigation, "
        ".breadcrumb, "
        ".breadcrumbs, "
        ".site-footer, "
        ".site-header, "
        "#cookie-notice"
    ):
        element.decompose()

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )

    return _clean_text(main.get_text(" ", strip=True))


def _extract_form_controls(html: str) -> int:
    soup = BeautifulSoup(html or "", "html.parser")

    return len(
        soup.select(
            "form input, "
            "form select, "
            "form textarea, "
            "form button"
        )
    )


def _extract_form_count(html: str) -> int:
    soup = BeautifulSoup(html or "", "html.parser")
    return len(soup.find_all("form"))


def _has_form_intent(text: str, title: str) -> bool:
    combined = f"{title} {text}".casefold()

    return any(
        phrase in combined
        for phrase in FORM_INTENT_PHRASES
    )


def _is_interaction_path(url: str) -> bool:
    path_text = urlsplit(url).path

    path_text = (
        path_text
        .replace("-", " ")
        .replace("_", " ")
        .replace("/", " ")
        .casefold()
    )

    words = set(path_text.split())

    return bool(words.intersection(INTERACTION_PAGE_TERMS))


def contains_not_found_indicator(
    html: str,
    extracted_text: str,
    title: str = "",
) -> bool:
    """
    Detect custom 404 pages even when the HTTP response is 200.
    """
    soup = BeautifulSoup(html or "", "html.parser")

    html_title = (
        soup.title.get_text(" ", strip=True)
        if soup.title
        else ""
    )

    body_text = (
        soup.body.get_text(" ", strip=True)
        if soup.body
        else soup.get_text(" ", strip=True)
    )

    combined = " ".join([
        html_title,
        title or "",
        body_text,
        extracted_text or "",
    ]).casefold()

    return any(
        indicator in combined
        for indicator in NOT_FOUND_INDICATORS
    )


def is_standalone_form_page(
    url: str,
    html: str,
    extracted_text: str,
    title: str,
) -> bool:
    """
    Reject pages primarily intended for form submission.

    Informational service pages containing enquiry or application
    forms remain eligible for ingestion.
    """
    soup = BeautifulSoup(html or "", "html.parser")

    forms = soup.find_all("form")

    if not forms:
        return False

    form_control_count = sum(
        len(form.find_all([
            "input",
            "select",
            "textarea",
            "button",
        ]))
        for form in forms
    )

    if form_control_count < MIN_FORM_CONTROLS:
        return False

    # Use content outside the form to determine whether this is
    # genuinely an informational page.
    meaningful_text = _extract_main_content(html)

    if len(meaningful_text) < len(extracted_text or ""):
        meaningful_text = _clean_text(extracted_text)

    if len(meaningful_text) >= MAX_FORM_PAGE_INFO_CHARACTERS:
        return False

    # Include title and headings when identifying form-oriented pages.
    headings = " ".join(
        heading.get_text(" ", strip=True)
        for heading in soup.find_all(["h1", "h2", "h3"])
    )

    page_identity = " ".join([
        urlsplit(url).path,
        title or "",
        headings,
    ]).casefold()

    page_identity = (
        page_identity
        .replace("-", " ")
        .replace("_", " ")
        .replace("/", " ")
    )

    has_form_intent = _has_form_intent(
        page_identity,
        "",
    )

    # Generic form titles such as Business Registration Form
    # are also recognized.
    title_or_heading_indicates_form = (
        "form" in page_identity
        or "application" in page_identity
    )

    # Contact, enquiry and similar pages need multiple controls
    # and very little explanatory content.
    is_interaction_page = _is_interaction_path(url)

    return (
        has_form_intent
        or title_or_heading_indicates_form
        or is_interaction_page
    )


def validate_html_page(
    url: str,
    html: str,
    extracted_text: str,
    title: str = "",
    http_status: int = 200,
    status_code: int | None = None,
) -> PageValidationResult:
    """
    Validate HTML pages before knowledge-base ingestion.

    Supports both http_status and status_code to maintain
    compatibility with existing crawler calls.
    """

    if status_code is not None:
        http_status = status_code

    archive = is_archive_url(url)

    # 1. HTTP status validation.
    if not 200 <= http_status < 300:
        reason = (
            "broken_archive_page"
            if archive and http_status == 404
            else "http_status_error"
        )

        return PageValidationResult(
            is_valid=False,
            rejection_reason=reason,
            is_archive_url=archive,
            meaningful_character_count=0,
        )

    # 2. Empty HTML.
    if not html or not html.strip():
        return PageValidationResult(
            is_valid=False,
            rejection_reason="empty_html",
            is_archive_url=archive,
            meaningful_character_count=0,
        )

    # 3. Detect custom 404 pages.
    if contains_not_found_indicator(
        html=html,
        extracted_text=extracted_text,
        title=title,
    ):
        reason = (
            "broken_archive_page"
            if archive
            else "page_not_found_indicator"
        )

        return PageValidationResult(
            is_valid=False,
            rejection_reason=reason,
            is_archive_url=archive,
            meaningful_character_count=0,
        )

    # 4. Extract meaningful content.
    meaningful_text = _extract_main_content(html)

    if not meaningful_text:
        meaningful_text = _clean_text(extracted_text)

    meaningful_count = len(meaningful_text)

    # 5. Detect standalone form pages before checking the
    # generic minimum-content threshold.
    if is_standalone_form_page(
        url=url,
        html=html,
        extracted_text=meaningful_text,
        title=title,
    ):
        return PageValidationResult(
            is_valid=False,
            rejection_reason="standalone_form_page",
            is_archive_url=archive,
            meaningful_character_count=meaningful_count,
        )

    # 6. Reject pages with insufficient meaningful content.
    if meaningful_count < MIN_MEANINGFUL_CHARACTERS:
        return PageValidationResult(
            is_valid=False,
            rejection_reason="insufficient_meaningful_content",
            is_archive_url=archive,
            meaningful_character_count=meaningful_count,
        )

    # 7. Accept meaningful service and informational pages.
    return PageValidationResult(
        is_valid=True,
        rejection_reason=None,
        is_archive_url=archive,
        meaningful_character_count=meaningful_count,
    )
