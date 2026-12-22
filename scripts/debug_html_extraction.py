
import asyncio
from sqlalchemy import text
import re
import unicodedata
from collections import Counter

from sales_assistant.infrastructure.database.session import (
    AsyncSessionLocal,
)

from bs4 import BeautifulSoup
from sales_assistant.infrastructure.scraping.html_parser import REMOVE_SELECTORS


from sales_assistant.infrastructure.scraping.html_parser import (
    parse_html,
)
from sales_assistant.modules.ingestion.normalizer import (
    normalize_blocks,
    build_cleaned_content,
)


DOCUMENT_VERSION_ID = "c94606a1-b54b-43aa-9e6a-6369fbe0f5ab"

async def main():
    # 1. Retrieve the actual stored HTML.
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                SELECT raw_content
                FROM document_versions
                WHERE id = :version_id
            """),
            {"version_id": DOCUMENT_VERSION_ID},
        )

        html = result.scalar_one()

    print("=" * 70)
    print("RAW HTML")
    print("=" * 70)
    print("Length:", len(html))

    # DIAGNOSTIC: Inspect the actual HTML DOM.
    soup = BeautifulSoup(html, "lxml")

    print("\n" + "=" * 70)
    print("RAW DOM INSPECTION")
    print("=" * 70)

    print("UL elements in raw DOM:", len(soup.find_all("ul")))
    print("LI elements in raw DOM:", len(soup.find_all("li")))

    # Mimic the parser's removal stage.
    for element in soup.select(",".join(REMOVE_SELECTORS)):
        element.decompose()

    print("\nAFTER REMOVE_SELECTORS")
    print("UL elements:", len(soup.find_all("ul")))
    print("LI elements:", len(soup.find_all("li")))

    # Inspect the shareholder heading and its parent structure.
    heading = soup.find(
        lambda tag: (
            tag.name == "h3"
            and "individual shareholder" in tag.get_text(
                " ", strip=True
            ).lower()
        )
    )

    print("\nSHAREHOLDER HEADING STRUCTURE")

    if heading:
        print("Heading:", heading.get_text(" ", strip=True))

        parent = heading.parent

        for level in range(5):
            if parent is None:
                break

            print(
                f"Parent {level + 1}:",
                parent.name,
                parent.get("class"),
                "Direct children:",
                [child.name for child in parent.children
                 if getattr(child, "name", None)]
            )

            parent = parent.parent

        print("\nFOLLOWING SIBLINGS")

        sibling = heading.next_sibling

        for index in range(8):
            if sibling is None:
                break

            if getattr(sibling, "name", None):
                print(
                    index,
                    sibling.name,
                    sibling.get_text(" ", strip=True)[:300]
                )

            sibling = sibling.next_sibling

    else:
        print("Individual shareholder heading not found.")

    soup = BeautifulSoup(html, "lxml")
    main = soup.find("main")

    print("\n" + "=" * 70)
    print("MAIN CONTENT STRUCTURE")
    print("=" * 70)

    if main:
        for index, child in enumerate(main.find_all(recursive=False)):
            print(f"\nSECTION {index + 1}")
            print("Tag:", child.name)
            print("ID:", child.get("id"))
            print("Classes:", child.get("class"))

            headings = child.find_all(
                ["h1", "h2", "h3"],
                limit=5
            )

            print(
                "Headings:",
                [h.get_text(" ", strip=True) for h in headings]
            )

            print(
                "Text preview:",
                child.get_text(" ", strip=True)[:250]
            )
    else:
        print("Main element not found.")


    # 2. Run the existing parser.
    parsed = parse_html(
        html,
        page_url=(
            "https://www.inzone.ae/product/"
            "dubai-mainland-company-formation/"
        ),
    )

    print("\nPARSER RESULTS")
    print("Title:", parsed["title"])
    print("Headings:", len(parsed["headings"]))
    print("Blocks:", len(parsed["blocks"]))
    print("Tables:", len(parsed["tables"]))

    # 3. Inspect extracted list blocks.
    print("\n" + "=" * 70)
    print("EXTRACTED LISTS")
    print("=" * 70)

    list_count = 0

    for block in parsed["blocks"]:
        if block["type"] == "list":
            list_count += 1
            print(f"\nList {list_count}:")
            print("Type:", block["type"])

            for item in block["items"]:
                print(" -", item)

    print("\nTotal extracted lists:", list_count)

    # 4. Inspect relevant extracted headings.
    print("\n" + "=" * 70)
    print("SHAREHOLDER HEADINGS")
    print("=" * 70)

    for heading in parsed["headings"]:
        if any(
            word in heading["text"].lower()
            for word in ["shareholder", "document"]
        ):
            print(heading["text"])

    # 5. Run the actual normalizer.
    normalized_blocks = normalize_blocks(parsed["blocks"])

    cleaned_content = build_cleaned_content(
        normalized_blocks
    )


    # 7. Diagnose whitespace.
    print("\n" + "=" * 70)
    print("WHITESPACE DIAGNOSTICS")
    print("=" * 70)

    print("Total characters:", len(cleaned_content))
    print("Newline count:", cleaned_content.count("\n"))
    print("Tab count:", cleaned_content.count("\t"))
    print("Ordinary spaces:", cleaned_content.count(" "))

    # Count Unicode whitespace characters.
    whitespace_counts = Counter(
        f"U+{ord(char):04X} {unicodedata.name(char, 'UNKNOWN')}"
        for char in cleaned_content
        if char.isspace()
    )

    print("\nWhitespace character distribution:")

    for character, count in whitespace_counts.most_common():
        print(character, ":", count)

    # Find invisible or suspicious characters.
    suspicious = []

    for index, char in enumerate(cleaned_content):
        category = unicodedata.category(char)

        if category == "Cf":
            suspicious.append({
                "index": index,
                "code": f"U+{ord(char):04X}",
                "name": unicodedata.name(char, "UNKNOWN"),
            })

    print("\nInvisible formatting characters:", len(suspicious))

    for item in suspicious[:30]:
        print(item)

    # Show the first 3000 characters as a Python representation.
    print("\nREPRESENTATION:")
    print(repr(cleaned_content[:3000]))

    # Identify unusually long whitespace sequences.
    sequences = re.findall(r"\s{3,}", cleaned_content)

    print("\nWhitespace sequences of 3+ characters:", len(sequences))

    for sequence in sequences[:20]:
        print(repr(sequence), "length:", len(sequence))


    print("\n" + "=" * 70)
    print("NORMALIZED CONTENT")
    print("=" * 70)

    print("Length:", len(cleaned_content))

    for keyword in [
        "passport copy",
        "passport sized photo",
        "residence visa",
        "emirates id",
        "certificate of incorporation",
        "board resolution",
        "ejari certificate",
    ]:
        print(
            f"{keyword}:",
            keyword.lower() in cleaned_content.lower(),
        )

    # 6. Save diagnostic output.
    with open(
        "debug_extracted_content.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(cleaned_content)

    print("\nSaved: debug_extracted_content.txt")

if __name__ == "__main__":
    asyncio.run(main())