
import pytest

from sales_assistant.infrastructure.scraping.url_scope import (
    is_excluded_url,
)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.inzone.ae/",
        "https://www.inzone.ae/dubai-wills-gold/",
        "https://www.inzone.ae/product/difc-wills/",
        "https://www.inzone.ae/blog/will-registration-in-uae/",
        "https://www.inzone.ae/dual-citizenship-application-form/",
        "https://www.inzone.ae/witnessing-of-signatures-form/",
        "https://www.inzone.ae/product/dubai-mainland-company-formation/",
        "https://www.inzone.ae/meydan-free-zone/",
        "https://www.inzone.ae/blog/business-setup-in-dubai/",
    ],
)
def test_service_and_content_urls_are_not_excluded(url):
    assert not is_excluded_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.inzone.ae/wp-admin/",
        "https://www.inzone.ae/wp-json/",
        "https://www.inzone.ae/wp-content/style.css",
        "https://www.inzone.ae/wp-content/image.jpg",
        "https://www.inzone.ae/assets/script.js",
    ],
)
def test_technical_urls_are_excluded(url):
    assert is_excluded_url(url)
