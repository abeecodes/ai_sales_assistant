
from bs4 import BeautifulSoup

# Paste a representative section of the raw HTML
# containing the shareholder headings and lists.
html = """
PASTE_RAW_HTML_HERE
"""

soup = BeautifulSoup(html, "lxml")

selectors = {
    "main": soup.find("main"),
    "article": soup.find("article"),
    "content": soup.find(id="content"),
    "body": soup.body,
}

for name, element in selectors.items():
    print(f"\n{'=' * 50}")
    print(f"SELECTOR: {name}")

    if element is None:
        print("NOT FOUND")
        continue

    text = element.get_text(" ", strip=True).lower()

    print("Contains shareholder:", "individual shareholder" in text)
    print("Contains passport copy:", "passport copy" in text)
    print("UL count:", len(element.find_all("ul")))
    print("LI count:", len(element.find_all("li")))

# Test the exact traversal logic used by your parser.
main = (
    soup.find("main")
    or soup.find("article")
    or soup.find(id="content")
    or soup.body
    or soup
)

print("\nSELECTED ROOT")
print("Tag:", main.name)
print("UL count:", len(main.find_all("ul")))
print("LI count:", len(main.find_all("li")))
