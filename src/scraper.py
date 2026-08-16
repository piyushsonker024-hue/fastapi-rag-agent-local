import logging
from dataclasses import dataclass
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup, Tag

logger = logging.getLogger(__name__)

USER_AGENT = "fastapi-rag-agent/0.1 (+local documentation ingestion bot)"
REQUEST_TIMEOUT = 10

_SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
_NOISE_TAGS = ("script", "style", "nav", "footer", "header", "aside", "form")
_HEADING_TAGS = {"h1": "#", "h2": "##", "h3": "###", "h4": "####", "h5": "#####", "h6": "######"}
_MAIN_SELECTORS = ("main", "article", "[role=main]", ".md-content__inner", "#content")


@dataclass
class ScrapedDocument:
    url: str
    title: str
    content: str


def get_sitemap_urls(sitemap_url: str) -> list[str]:
    try:
        response = requests.get(
            sitemap_url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
    except requests.RequestException:
        logger.exception("Failed to fetch sitemap: %s", sitemap_url)
        raise

    root = ElementTree.fromstring(response.content)
    urls = [loc.text.strip() for loc in root.findall(".//sm:loc", _SITEMAP_NS) if loc.text]
    logger.info("sitemap discovered: %d urls from %s", len(urls), sitemap_url)
    return urls


def fetch_page(url: str) -> str | None:
    try:
        response = requests.get(
            url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
    except requests.RequestException:
        logger.warning("Failed to fetch page: %s", url, exc_info=True)
        return None
    return response.text


def _find_main_content(soup: BeautifulSoup) -> Tag:
    for selector in _MAIN_SELECTORS:
        found = soup.select_one(selector)
        if found is not None:
            return found
    return soup.body or soup


def _extract_title(soup: BeautifulSoup) -> str:
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(strip=True)
    return ""


def extract_content(html: str, url: str) -> ScrapedDocument | None:
    soup = BeautifulSoup(html, "html.parser")
    title = _extract_title(soup)

    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()

    main = _find_main_content(soup)

    lines: list[str] = []
    for element in main.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "pre", "li"]):
        if element.name in _HEADING_TAGS:
            text = element.get_text(" ", strip=True)
            if text:
                lines.append(f"{_HEADING_TAGS[element.name]} {text}")
        elif element.name == "pre":
            code = element.get_text()
            if code.strip():
                lines.append(f"```\n{code.strip()}\n```")
        elif element.name == "li":
            text = element.get_text(" ", strip=True)
            if text:
                lines.append(f"- {text}")
        else:
            text = element.get_text(" ", strip=True)
            if text:
                lines.append(text)

    content = "\n\n".join(lines).strip()
    if not content:
        logger.warning("No extractable content found for %s", url)
        return None

    return ScrapedDocument(url=url, title=title, content=content)


def scrape_site(sitemap_url: str) -> list[ScrapedDocument]:
    urls = get_sitemap_urls(sitemap_url)
    documents: list[ScrapedDocument] = []

    for url in urls:
        html = fetch_page(url)
        if html is None:
            continue
        document = extract_content(html, url)
        if document is not None:
            documents.append(document)

    logger.info("pages scraped: %d/%d", len(documents), len(urls))
    return documents
