
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag


HEADING_TAGS = {"h1", "h2", "h3", "h4"}

REMOVE_SELECTORS = [
    "script",
    "style",
    "noscript",
    "iframe",
    "svg",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "[role='navigation']",
    "[role='banner']",
    "[role='contentinfo']",
    ".cookie-banner",
    ".cookie-notice",
    ".popup",
    ".modal",
]


def clean_text(element: Tag) -> str:
    return element.get_text(" ", strip=True)


def extract_table(table: Tag) -> dict:
    rows = []

    for tr in table.find_all("tr"):
        cells = []

        for cell in tr.find_all(["th", "td"], recursive=False):
            cells.append({
                "text": clean_text(cell),
                "type": cell.name,
                "colspan": int(cell.get("colspan", 1)),
                "rowspan": int(cell.get("rowspan", 1)),
            })

        if cells:
            rows.append(cells)

    caption = table.find("caption")

    return {
        "caption": clean_text(caption) if caption else "",
        "rows": rows,
    }


def extract_list(list_element: Tag) -> dict:
    items = []

    for item in list_element.find_all("li", recursive=False):
        items.append(clean_text(item))

    return {
        "type": list_element.name,
        "items": items,
    }


def parse_html(html: str, page_url: str = "") -> dict:
    soup = BeautifulSoup(html, "lxml")

    for element in soup.select(",".join(REMOVE_SELECTORS)):
        element.decompose()

    title = (
        clean_text(soup.title)
        if soup.title
        else ""
    )

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find(id="content")
        or soup.body
        or soup
    )

    headings = []
    blocks = []
    tables = []
    section_path = []

    def walk(element):
        for child in element.children:
            if not isinstance(child, Tag):
                continue

            tag = child.name.lower()

            if tag in HEADING_TAGS:
                heading_text = clean_text(child)

                if heading_text:
                    level = int(tag[1])

                    headings.append({
                        "level": level,
                        "text": heading_text,
                    })

                    section_path[:] = [
                        item for item in section_path
                        if item["level"] < level
                    ]

                    section_path.append({
                        "level": level,
                        "text": heading_text,
                    })

                    blocks.append({
                        "type": "heading",
                        "level": level,
                        "text": heading_text,
                        "section": list(section_path),
                    })

            elif tag == "p":
                paragraph = clean_text(child)

                if paragraph:
                    blocks.append({
                        "type": "paragraph",
                        "text": paragraph,
                        "section": list(section_path),
                    })

            elif tag in {"ul", "ol"}:
                result = extract_list(child)

                if result["items"]:
                    blocks.append({
                        "type": "list",
                        **result,
                        "section": list(section_path),
                    })

            elif tag == "table":
                result = extract_table(child)

                if result["rows"]:
                    tables.append(result)

                    blocks.append({
                        "type": "table",
                        **result,
                        "section": list(section_path),
                    })

            else:
                walk(child)

    walk(main)

    links = []

    for anchor in main.find_all("a", href=True):
        href = anchor["href"].strip()

        if not href:
            continue

        links.append({
            "text": clean_text(anchor),
            "url": urljoin(page_url, href) if page_url else href,
        })

    text_parts = []

    for block in blocks:

        if block["type"] == "table":
            if block["caption"]:
                text_parts.append(block["caption"])

            for row in block["rows"]:
                text_parts.append(
                    " | ".join(
                        cell["text"] for cell in row
                    )
                )

        elif block["type"] == "list":
            text_parts.extend(block["items"])

        elif block["type"] in {"heading", "paragraph"}:
            text_parts.append(block["text"])

    return {
        "title": title,
        "headings": headings,
        "text": "\n".join(text_parts),
        "blocks": blocks,
        "tables": tables,
        "links": links,
    }
