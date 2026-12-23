
import pytest

from sales_assistant.infrastructure.scraping.page_validator import (
    validate_html_page,
)


def test_valid_normal_page_is_accepted():
    text = "Business setup information " * 15

    result = validate_html_page(
        url="https://www.inzone.ae/business-setup/",
        html=f"<html><body><p>{text}</p></body></html>",
        extracted_text=text,
        title="Business Setup",
        http_status=200,
    )

    assert result.is_valid is True
    assert result.rejection_reason is None


def test_archive_url_is_not_automatically_rejected():
    text = "Business license information " * 15

    result = validate_html_page(
        url="https://www.inzone.ae/blog/tag/business-license/",
        html=f"<html><body><p>{text}</p></body></html>",
        extracted_text=text,
        title="Business License",
        http_status=200,
    )

    assert result.is_archive_url is True
    assert result.is_valid is True


def test_broken_archive_http_404():
    result = validate_html_page(
        url="https://www.inzone.ae/blog/tag/business-license/page/3/",
        html="<html><body>404 Not Found</body></html>",
        extracted_text="404 Not Found",
        title="Page Not Found",
        http_status=404,
    )

    assert result.is_valid is False
    assert result.rejection_reason == "broken_archive_page"


def test_custom_404_with_http_200():
    html = """
    <html>
        <head><title>Page Not Found</title></head>
        <body><h1>Sorry, this page doesn't exist</h1></body>
    </html>
    """

    result = validate_html_page(
        url="https://www.inzone.ae/blog/tag/business-license/page/3/",
        html=html,
        extracted_text="Sorry, this page doesn't exist",
        title="Page Not Found",
        http_status=200,
    )

    assert result.is_valid is False
    assert result.rejection_reason == "broken_archive_page"


def test_insufficient_content_is_rejected():
    result = validate_html_page(
        url="https://www.inzone.ae/some-page/",
        html="<html><body><p>Short text</p></body></html>",
        extracted_text="Short text",
        title="Some Page",
        http_status=200,
    )

    assert result.is_valid is False
    assert result.rejection_reason == "insufficient_meaningful_content"

from sales_assistant.infrastructure.scraping.page_validator import (
    validate_html_page,
)


def test_application_form_page_is_rejected():
    html = """
    <html>
      <head><title>Dual Citizenship Application Form</title></head>
      <body>
        <h1>Dual Citizenship Application Form</h1>
        <form>
          <input name="name">
          <input name="email">
          <input name="phone">
          <select name="nationality"></select>
          <textarea name="details"></textarea>
          <button type="submit">Submit Application</button>
        </form>
      </body>
    </html>
    """

    result = validate_html_page(
        url="https://www.inzone.ae/dual-citizenship-application-form/",
        html=html,
        extracted_text="",
        title="Dual Citizenship Application Form",
    )

    assert result.is_valid is False
    assert result.rejection_reason == "standalone_form_page"


def test_different_application_form_is_rejected():
    html = """
    <html>
      <head><title>Business Registration Form</title></head>
      <body>
        <h1>Business Registration Form</h1>
        <form>
          <input name="name">
          <input name="email">
          <input name="phone">
          <input name="company">
          <button type="submit">Submit</button>
        </form>
      </body>
    </html>
    """

    result = validate_html_page(
        url="https://www.inzone.ae/business-registration/",
        html=html,
        extracted_text="",
        title="Business Registration Form",
    )

    assert result.is_valid is False
    assert result.rejection_reason == "standalone_form_page"


def test_informational_page_with_embedded_form_is_accepted():
    information = (
        "Our business setup services provide assistance with "
        "company formation, licensing, visa processing, office "
        "solutions, banking support and compliance requirements. "
        "Our consultants explain the available jurisdictions, "
        "business activities, costs, documentation requirements "
        "and expected processing procedures. "
    ) * 5

    html = f"""
    <html>
      <head><title>Business Setup Services</title></head>
      <body>
        <main>
          <h1>Business Setup Services</h1>
          <p>{information}</p>
          <form>
            <input name="name">
            <input name="email">
            <input name="phone">
            <button type="submit">Enquire Now</button>
          </form>
        </main>
      </body>
    </html>
    """

    result = validate_html_page(
        url="https://www.inzone.ae/business-setup/",
        html=html,
        extracted_text=information,
        title="Business Setup Services",
    )

    assert result.is_valid is True
    assert result.rejection_reason is None


def test_contact_page_with_only_a_form_is_rejected():
    html = """
    <html>
      <head><title>Contact Us</title></head>
      <body>
        <h1>Contact Us</h1>
        <form>
          <input name="name">
          <input name="email">
          <input name="phone">
          <textarea name="message"></textarea>
          <button type="submit">Send Message</button>
        </form>
      </body>
    </html>
    """

    result = validate_html_page(
        url="https://www.inzone.ae/contact/",
        html=html,
        extracted_text="Contact us",
        title="Contact Us",
    )

    assert result.is_valid is False
    assert result.rejection_reason == "standalone_form_page"



def test_informational_page_with_application_form_is_accepted():

    # More than 1,000 characters of genuine informational content.
    information = """
    Dual citizenship provides individuals with the opportunity
    to obtain citizenship in another country while retaining
    their existing nationality, subject to the applicable laws.

    Citizenship by investment programmes are available in
    several countries, including Antigua and Barbuda, Dominica,
    Grenada, St Kitts and Nevis, Saint Lucia and Vanuatu.

    Each programme has different eligibility requirements,
    investment options, government contributions, processing
    timelines and due diligence procedures.

    Applicants should understand the different investment
    routes before selecting a citizenship programme. These
    routes may include contributions to national development
    funds, approved real estate investments and other eligible
    investment options.

    The application process generally involves preparing
    personal documentation, completing due diligence checks,
    submitting the required application documents and paying
    the applicable government and professional fees.

    Family applications may also be available depending on
    the programme. Spouses, dependent children and other
    qualifying family members may be included subject to
    individual programme requirements.

    Applicants should carefully review the eligibility
    criteria, investment requirements, documentation and
    associated costs before proceeding with an application.
    """ * 3

    assert len(information.strip()) > 1000

    html = f"""
    <html>
      <head>
        <title>Dual Citizenship Application Form</title>
      </head>

      <body>
        <main>
          <h1>Dual Citizenship Application Form</h1>

          <h2>Citizenship by Investment Information</h2>

          <p>{information}</p>

          <h2>Complete Your Application</h2>

          <form>
            <input type="text" name="full_name">
            <input type="email" name="email">
            <input type="tel" name="phone">
            <input type="text" name="nationality">

            <select name="citizenship_programme">
              <option>Antigua and Barbuda</option>
            </select>

            <textarea name="additional_details"></textarea>

            <button type="submit">
              Submit Application
            </button>
          </form>
        </main>
      </body>
    </html>
    """

    result = validate_html_page(
        url=(
            "https://www.inzone.ae/"
            "dual-citizenship-information/"
        ),
        html=html,
        extracted_text=information,
        title="Dual Citizenship Application Form",
        http_status=200,
    )

    assert result.is_valid is True
    assert result.rejection_reason is None
    assert result.meaningful_character_count > 1000