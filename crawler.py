import requests
import time
import logging
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
from dataclasses import dataclass, field
from typing import Optional, Callable
from config import (
    MAX_PAGES,
    REQUEST_DELAY,
    REQUEST_TIMEOUT,
    MAX_CONTENT_LENGTH,
    EXCLUDED_URL_PATTERNS,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PageData:
    """داده‌های یک صفحه وب"""
    url: str
    title: str
    content: str
    links: list[str] = field(default_factory=list)


class WebCrawler:
    """
    Crawl وب‌سایت با الگوریتم BFS.
    - فقط صفحات همان دامنه را crawl می‌کند
    - URL pattern های مشخص را نادیده می‌گیرد (مثل /blog/)
    - فایل‌های غیر HTML را رد می‌کند
    """

    def __init__(
        self,
        base_url: str,
        max_pages: int = MAX_PAGES,
        excluded_patterns: list[str] = None,
        progress_callback: Optional[Callable] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.domain = urlparse(base_url).netloc
        self.max_pages = max_pages
        self.excluded_patterns = excluded_patterns or EXCLUDED_URL_PATTERNS
        self.progress_callback = progress_callback

        self.visited: set[str] = set()
        self.pages: list[PageData] = []

        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                )
            }
        )

    
    def _is_same_domain(self, url: str) -> bool:
        """چک می‌کند URL متعلق به همان دامنه است"""
        return urlparse(url).netloc == self.domain

    def _is_excluded(self, url: str) -> bool:
        """چک می‌کند URL باید نادیده گرفته شود"""
        for pattern in self.excluded_patterns:
            if pattern in url:
                logger.debug("URL حذف شد (pattern: %s): %s", pattern, url)
                return True
        return False

    def _is_valid_url(self, url: str) -> bool:
        """
        فایل‌های غیر HTML، anchor-only و URL های نامعتبر را فیلتر می‌کند
        """
        parsed = urlparse(url)

        skip_extensions = (
            ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg",
            ".zip", ".rar", ".mp4", ".mp3", ".doc", ".docx",
            ".xls", ".xlsx", ".exe", ".dmg",
        )
        if any(parsed.path.lower().endswith(ext) for ext in skip_extensions):
            return False

        if parsed.fragment and not parsed.path:
            return False

        if parsed.scheme not in ("http", "https"):
            return False

        return True

    def _normalize_url(self, url: str) -> str:
        """fragment را حذف و slash آخر را یکسان می‌کند"""
        parsed = urlparse(url)
        normalized = parsed._replace(fragment="").geturl()
        return normalized.rstrip("/")

    
    def _extract_content(self, soup: BeautifulSoup) -> str:
        """
        تگ‌های اضافه را حذف کرده و متن اصلی را استخراج می‌کند
        """
        for tag in soup(
            ["script", "style", "nav", "footer",
             "header", "aside", "form", "iframe",
             "noscript", "meta", "link"]
        ):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        cleaned = "\n".join(lines)

        return cleaned[:MAX_CONTENT_LENGTH]

    def _extract_links(self, soup: BeautifulSoup, current_url: str) -> list[str]:
        """
        لینک‌های داخلی صفحه را استخراج و فیلتر می‌کند
        """
        links = []
        seen = set()

        for anchor in soup.find_all("a", href=True):
            href = anchor["href"].strip()
            if not href or href.startswith("javascript:") or href.startswith("mailto:"):
                continue

            absolute = urljoin(current_url, href)
            normalized = self._normalize_url(absolute)

            if normalized in seen:
                continue
            seen.add(normalized)

            if (
                self._is_same_domain(normalized)
                and self._is_valid_url(normalized)
                and not self._is_excluded(normalized)
                and normalized not in self.visited
            ):
                links.append(normalized)

        return links

    
    def _fetch_page(self, url: str) -> Optional[PageData]:
        """
        یک URL را fetch کرده و PageData برمی‌گرداند.
        در صورت خطا None برمی‌گرداند.
        """
        try:
            response = self.session.get(url, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "")
            if "text/html" not in content_type:
                return None

            soup = BeautifulSoup(response.text, "lxml")

            title = (
                soup.title.string.strip()
                if soup.title and soup.title.string
                else url
            )
            content = self._extract_content(soup)
            links = self._extract_links(soup, url)

            if len(content) < 100:
                logger.debug("صفحه خیلی کوتاه، رد شد: %s", url)
                return None

            return PageData(url=url, title=title, content=content, links=links)

        except requests.exceptions.Timeout:
            logger.warning("Timeout برای: %s", url)
            return None
        except requests.exceptions.ConnectionError:
            logger.warning("خطای اتصال برای: %s", url)
            return None
        except requests.exceptions.HTTPError as e:
            logger.warning("HTTP Error %s برای: %s", e.response.status_code, url)
            return None
        except Exception as e:
            logger.warning("خطای ناشناخته برای %s: %s", url, e)
            return None

    
    def crawl(self) -> list[PageData]:
        """
        وب‌سایت را با BFS crawl می‌کند.

        Returns:
            list[PageData]: لیست صفحات crawl شده
        """
        queue: list[str] = [self.base_url]
        self.visited.add(self.base_url)
        self.pages = []

        logger.info("شروع crawl: %s", self.base_url)
        logger.info("Pattern های حذف شده: %s", self.excluded_patterns)

        while queue and len(self.pages) < self.max_pages:
            url = queue.pop(0)

            logger.info(
                "[%d/%d] در حال crawl: %s",
                len(self.pages) + 1,
                self.max_pages,
                url,
            )

            page = self._fetch_page(url)

            if page:
                self.pages.append(page)
                logger.info(
                    "✅ crawl شد | عنوان: %s | لینک‌های جدید: %d",
                    page.title[:50],
                    len(page.links),
                )

                for link in page.links:
                    if link not in self.visited:
                        self.visited.add(link)
                        queue.append(link)
            else:
                logger.info("⏭️ رد شد: %s", url)

            if self.progress_callback:
                progress = min(len(self.pages) / self.max_pages, 1.0)
                self.progress_callback(progress, url)

            time.sleep(REQUEST_DELAY)

        logger.info(
            "Crawl تمام شد. %d صفحه از %d URL بازدید شده جمع‌آوری شد.",
            len(self.pages),
            len(self.visited),
        )
        return self.pages

    
    def get_stats(self) -> dict:
        """آمار crawl را برمی‌گرداند"""
        return {
            "total_pages": len(self.pages),
            "total_visited": len(self.visited),
            "total_content_chars": sum(len(p.content) for p in self.pages),
            "avg_content_length": (
                sum(len(p.content) for p in self.pages) // len(self.pages)
                if self.pages else 0
            ),
        }