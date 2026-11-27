
import pandas as pd
import requests
from bs4 import BeautifulSoup
from urllib.robotparser import RobotFileParser
from urllib.parse import urlparse
import time
import json
import os

# FILES
INPUT_FILE = "data/raw/books.csv"
OUTPUT_FILE = "data/raw/books_scraped.csv"

# SETTINGS
LIMIT = 5000
DELAY = 2

HEADERS = {
    "User-Agent": "EducationalBookResearch/1.0"
}

BASE_URL = "https://bookmarks.reviews"

# 1. CHECK SCRAPING PERMISSION
print("Checking website robots.txt...")

try:
    response = requests.get(
        BASE_URL + "/robots.txt",
        headers=HEADERS,
        timeout=20
    )
    response.raise_for_status()

    robots = RobotFileParser()
    robots.parse(response.text.splitlines())

    if not robots.can_fetch(HEADERS["User-Agent"], BASE_URL + "/bookmark/"):
        print("Scraping is not allowed by robots.txt.")
        raise SystemExit

except requests.RequestException as error:
    print("Could not verify robots.txt:", error)
    print("Stopping. Do not scrape until permission is confirmed.")
    raise SystemExit

# 2. LOAD BOOK URLS
df = pd.read_csv(INPUT_FILE)

df = df.dropna(subset=["url"])
df = df.drop_duplicates(subset=["url"])

urls = df["url"].head(LIMIT).tolist()

print("Books to process:", len(urls))

# 3. SCRAPE BOOK PAGES
scraped_books = []

session = requests.Session()
session.headers.update(HEADERS)

for index, url in enumerate(urls, start=1):

    print(f"Scraping book {index}/{len(urls)}")

    try:
        response = session.get(url, timeout=20)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        book = {
            "url": url,
            "title": None,
            "author": None,
            "publisher": None,
            "date_published": None,
            "isbn": None,
            "genres": None,
            "description": None,
            "overall_label": None,
            "review_count": None,
            "status": "ok"
        }

        # Extract structured book information
        for script in soup.find_all(
            "script",
            type="application/ld+json"
        ):
            try:
                data = json.loads(script.string or script.get_text())

                objects = data if isinstance(data, list) else [data]

                for item in objects:
                    if not isinstance(item, dict):
                        continue

                    if item.get("@type") == "Book":
                        book["title"] = item.get("name")

                        author = item.get("author")
                        if isinstance(author, dict):
                            book["author"] = author.get("name")
                        elif isinstance(author, list):
                            book["author"] = ", ".join(
                                a.get("name", "") for a in author
                                if isinstance(a, dict)
                            )

                        book["isbn"] = item.get("isbn")
                        book["description"] = item.get("description")
                        book["date_published"] = item.get("datePublished")

            except (json.JSONDecodeError, TypeError):
                continue

        # Extract visible page information
        if not book["title"]:
            heading = soup.find("h1")
            if heading:
                book["title"] = heading.get_text(" ", strip=True)

        if not book["title"]:
            book["status"] = "missing_title"

        scraped_books.append(book)

    except requests.RequestException as error:
        print("Request error:", error)

        scraped_books.append({
            "url": url,
            "title": None,
            "author": None,
            "publisher": None,
            "date_published": None,
            "isbn": None,
            "genres": None,
            "description": None,
            "overall_label": None,
            "review_count": None,
            "status": "error"
        })

    time.sleep(DELAY)

    # Save progress every 100 books
    if index % 100 == 0:
        pd.DataFrame(scraped_books).to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig"
        )
        print("Progress saved:", index)

# 4. SAVE FINAL DATASET
result = pd.DataFrame(scraped_books)

result.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nSCRAPING FINISHED")
print("Total attempted:", len(result))
print("Successful pages:", (result["status"] == "ok").sum())
print("Output:", OUTPUT_FILE)
