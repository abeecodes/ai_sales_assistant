from sales_assistant.infrastructure.scraping.html_parser import parse_html


def test_parse_html():
    html = """
    <html>
    <head><title>Mainland Company Formation</title></head>
    <body>
        <nav>Home</nav>
        <main>
            <h1>Dubai Mainland Company Formation</h1>
            <p>Start a business in Dubai.</p>
            <h2>Required Documents</h2>
            <ul>
                <li>Passport copy</li>
                <li>Visa copy</li>
            </ul>
            <table>
                <tr><th>Service</th><th>Cost</th></tr>
                <tr><td>License</td><td>AED 10,000</td></tr>
            </table>
            <a href="/contact-us/">Contact InZone</a>
        </main>
        <footer>Copyright</footer>
    </body>
    </html>
    """

    result = parse_html(
        html,
        page_url="https://www.inzone.ae/",
    )

    assert result["title"] == "Mainland Company Formation"
    assert "Home" not in result["text"]
    assert "Copyright" not in result["text"]
    assert "AED 10,000" in result["text"]
    assert len(result["headings"]) == 2
    assert len(result["tables"]) == 1
    assert len(result["links"]) == 1
    assert result["links"][0]["url"] == (
        "https://www.inzone.ae/contact-us/"
    )
    
    table = result["tables"][0]

    assert table["rows"][0][0]["text"] == "Service"
    assert table["rows"][0][1]["text"] == "Cost"
    assert table["rows"][1][0]["text"] == "License"
    assert table["rows"][1][1]["text"] == "AED 10,000"


def test_extracts_all_heading_levels():
    html = """
    <main>
        <h1>Main</h1>
        <h5>Subsection</h5>
        <h6>Detail</h6>
        <p>Details here.</p>
    </main>
    """

    result = parse_html(html)

    assert len(result["headings"]) == 3
    assert result["headings"][1]["level"] == 5
    assert result["headings"][2]["level"] == 6


def test_heading_hierarchy_is_preserved():
    html = """
    <main>
        <h1>Company Setup</h1>
        <section>
            <h2>Documents</h2>
            <p>Passport copy required.</p>
        </section>
        <p>General information.</p>
    </main>
    """

    result = parse_html(html)

    document_paragraph = next(
        block for block in result["blocks"]
        if block.get("text") == "Passport copy required."
    )

    general_paragraph = next(
        block for block in result["blocks"]
        if block.get("text") == "General information."
    )

    assert [item["text"] for item in document_paragraph["section"]] == [
        "Company Setup",
        "Documents",
    ]

    assert [item["text"] for item in general_paragraph["section"]] == [
        "Company Setup",
    ]


def test_nested_table_rows_are_not_added_to_parent_table():
    html = """
    <main>
        <table>
            <tr>
                <th>Service</th>
                <th>Details</th>
            </tr>
            <tr>
                <td>License</td>
                <td>
                    <table>
                        <tr><td>Nested information</td></tr>
                    </table>
                </td>
            </tr>
        </table>
    </main>
    """

    result = parse_html(html)

    assert len(result["tables"]) == 1
    assert len(result["tables"][0]["rows"]) == 2
    assert result["tables"][0]["rows"][1][0]["text"] == "License"


def test_duplicate_links_are_removed():
    html = """
    <main>
        <a href="/contact-us/">Contact</a>
        <a href="/contact-us/">Contact again</a>
        <a href="/about-us/">About</a>
    </main>
    """

    result = parse_html(
        html,
        page_url="https://www.inzone.ae/",
    )

    assert len(result["links"]) == 2
    assert result["links"][0]["url"] == (
        "https://www.inzone.ae/contact-us/"
    )
    assert result["links"][1]["url"] == (
        "https://www.inzone.ae/about-us/"
    )