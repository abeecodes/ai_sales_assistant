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