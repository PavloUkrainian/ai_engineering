"""
Модуль завантаження, парсингу, очищення та дедуплікації документів (Ingestion Pipeline).
Підтримує формати PDF, Markdown, HTML зі складними edge-кейсами:
- багатосторінкові PDF з повторюваними колонтитулами (running headers/footers), номерами сторінок, розірваними дефісами (soft-hyphens), Unicode-лігатурами та таблицями;
- «брудний» портальний HTML з банерами cookies, хлібними крихтами, сайдбарами, скриптами, коментарями, вкладеними таблицями (`<table>`) та списками (`<ul>/<ol>/<dl>`);
- багаторівневі нормативні Markdown-акти з YAML frontmatter, GFM-таблицями, кодовими блоками та підрозділами;
- дворівневу дедуплікацію:
  1) Exact Content Hash (SHA-256) після канонічного очищення (ловить ідентичні тексти навіть із різними колонтитулами або в різних форматах MD vs HTML vs PDF);
  2) Near-Duplicate Jaccard Shingle Deduplication (3-грами слів, поріг >= 0.88) для виявлення переформатованих ревізій/дзеркал із незначними змінами шапки чи приміток.
"""

import hashlib
import html
import logging
import os
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from bs4 import BeautifulSoup, Comment
from pypdf import PdfReader
import tiktoken

logger = logging.getLogger(__name__)

# Ініціалізація токенізатора для підрахунку токенів
try:
    _tokenizer = tiktoken.get_encoding("cl100k_base")
except Exception:
    _tokenizer = None


def count_tokens(text: str) -> int:
    """Підрахунок кількості токенів у тексті."""
    if _tokenizer is not None:
        try:
            return len(_tokenizer.encode(text))
        except Exception:
            pass
    return max(1, len(text) // 4)


@dataclass
class DocumentSection:
    """Структурний розділ або стаття документа."""
    title: str
    text: str
    level: int = 2


@dataclass
class IngestedDocument:
    """Результат обробки та очищення вихідного документа."""
    doc_id: str
    title: str
    doc_type: str
    version_date: str
    source_file: str
    file_format: str
    content_hash: str
    clean_text: str
    sections: List[DocumentSection] = field(default_factory=list)
    raw_char_count: int = 0
    clean_char_count: int = 0
    token_count: int = 0
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None
    duplicate_type: Optional[str] = None
    similarity_score: Optional[float] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sections"] = [asdict(s) for s in self.sections]
        return d


class TextCleaner:
    """Нормалізація та очищення тексту від артефактів сканування, PDF-колонтитулів та HTML-розмітки."""

    LIGATURE_MAP = {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\uf0b7": "- ",  # Microsoft Word Symbol Private Use bullet (FinCEN / government PDFs)
        "\uf0a7": "§",   # Word Symbol section sign
        "\u2022": "- ",  # Standard bullet
        "\u00ad": "",    # soft hyphen
        "\u200b": "",    # zero-width space
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",    # BOM
        "\u00a0": " ",   # NBSP
    }

    @classmethod
    def clean(cls, text: str) -> str:
        if not text:
            return ""

        # 1. Заміна типографських лігатур PDF, PUA-булітів MS Word, soft-hyphens та керуючих символів
        for src, dst in cls.LIGATURE_MAP.items():
            text = text.replace(src, dst)
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # 2. Видалення номерів сторінок (включно з окремими рядками-цифрами на межі сторінок, римськими цифрами (v)/(vi), Page X of Y)
        text = re.sub(
            r'(?im)^\s*(?:page|сторінка|стор\.)\s+\d+(?:\s*(?:of|з|із|/)\s*\d+)?\s*$',
            '',
            text,
        )
        text = re.sub(r'(?m)^\s*-\s*\d+\s*-\s*$', '', text)
        text = re.sub(r'(?m)^\s*\([ivxlcdmIVXLCDM]{1,6}\)\s*$', '', text)
        # Видалення рядків Table of Contents з пунктирними лідерами ("1. SCOPE ................. 1")
        text = re.sub(r'(?m)^.*(?:\.\s*){5,}\s*[A-Za-z0-9\-\(\)]+\s*$', '', text)
        text = re.sub(
            r'(?im)^\s*(?:CONFIDENTIAL|INTERNAL COMPLIANCE COPY|OFFICIAL REGULATORY GAZETTE|UNCONTROLLED PRINT COPY)\s*(?:\|.*)?$',
            '',
            text,
        )

        # 3. Склеювання розірваних переносів слів на межі рядків (наприклад, "доку-\nмент" -> "документ", "identi-\nfication" -> "identification")
        text = re.sub(r'(\b[A-Za-zА-Яа-яЇїІіЄєҐґ]{2,})-\s*\n\s*([a-zа-яїієґ]{2,}\b)', r'\1\2', text)

        # 4. Нормалізація повторюваних горизонтальних пробілів та табуляцій
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r' *\n *', '\n', text)

        # 5. Нормалізація надлишкових порожніх рядків (не більше двох підряд)
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    @staticmethod
    def canonical_fingerprint_text(text: str) -> str:
        """Канонічне представлення тексту для крос-форматної дедуплікації (ігнорує регістр, пунктуацію та форматування таблиць)."""
        lowered = text.lower()
        tokens = re.findall(r'[a-zа-яїієґ0-9]+', lowered)
        return " ".join(tokens)

    @classmethod
    def word_shingles(cls, text: str, k: int = 3) -> Set[str]:
        """Генерує множину k-грам слів (shingles) для пошуку нечітких дублікатів (Near-Duplicate Jaccard)."""
        tokens = re.findall(r'[a-zа-яїієґ0-9]+', text.lower())
        if not tokens:
            return set()
        if len(tokens) < k:
            return {" ".join(tokens)}
        return {" ".join(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


class MarkdownParser:
    """Парсер документів у форматі Markdown (.md), включно з YAML frontmatter, таблицями та багаторівневими секціями."""

    @classmethod
    def parse(cls, filepath: Path) -> IngestedDocument:
        raw_text = filepath.read_text(encoding="utf-8")
        text_body = raw_text

        title = filepath.stem.replace("_", " ").title()
        doc_type = "document"
        version_date = "unknown"

        # 1. Підтримка YAML Frontmatter (--- ... --- на початку документа)
        fm_match = re.match(r'^\s*---\s*\n(.*?)\n---\s*\n', raw_text, flags=re.DOTALL)
        if fm_match:
            fm_block = fm_match.group(1)
            text_body = raw_text[fm_match.end():]
            for fm_line in fm_block.split("\n"):
                if ":" in fm_line:
                    k, v = fm_line.split(":", 1)
                    k_clean = k.strip().lower()
                    v_clean = v.strip().strip('"').strip("'")
                    if k_clean == "title" and v_clean:
                        title = v_clean
                    elif k_clean in ("doc_type", "type", "document_type") and v_clean:
                        doc_type = v_clean
                    elif k_clean in ("version_date", "effective_date", "date") and v_clean:
                        version_date = v_clean

        clean_full = TextCleaner.clean(text_body)
        lines = clean_full.split("\n")

        sections: List[DocumentSection] = []
        current_sec_title = "Вступ"
        current_sec_level = 2
        current_sec_lines: List[str] = []
        in_code_block = False

        for line in lines:
            line_str = line.strip()

            if line_str.startswith("```"):
                in_code_block = not in_code_block
                current_sec_lines.append(line)
                continue

            if in_code_block:
                current_sec_lines.append(line)
                continue

            # Вилучення головного заголовка H1
            if line_str.startswith("# ") and title == filepath.stem.replace("_", " ").title():
                title = line_str[2:].strip()
                continue
            elif line_str.startswith("# ") and line_str[2:].strip() == title:
                continue

            # Вилучення метаданих з блокквотів
            if line_str.startswith("> **Document Type:**"):
                m = re.search(r'\*\*Document Type:\*\*\s*([^\s\*|]+)', line_str)
                if m:
                    doc_type = m.group(1).strip()
                continue
            if line_str.startswith("> **Effective Date / Version:**"):
                m = re.search(r'\*\*Effective Date / Version:\*\*\s*([^\s\*|]+)', line_str)
                if m:
                    version_date = m.group(1).strip()
                continue

            # Розділи другого та третього рівнів (##, ###)
            if line_str.startswith("## ") or line_str.startswith("### "):
                if current_sec_lines:
                    sec_text = "\n".join(current_sec_lines).strip()
                    if sec_text:
                        sections.append(DocumentSection(title=current_sec_title, text=sec_text, level=current_sec_level))
                    current_sec_lines = []

                if line_str.startswith("## "):
                    current_sec_title = line_str[3:].strip()
                    current_sec_level = 2
                else:
                    current_sec_title = line_str[4:].strip()
                    current_sec_level = 3
                continue

            # Пропуск горизонтальних розділювальних ліній (але НЕ рядків таблиць Markdown |---|---|)
            if line_str in ("---", "***", "___"):
                continue

            current_sec_lines.append(line)

        if current_sec_lines:
            sec_text = "\n".join(current_sec_lines).strip()
            if sec_text:
                sections.append(DocumentSection(title=current_sec_title, text=sec_text, level=current_sec_level))

        combined_text = "\n\n".join([f"{s.title}:\n{s.text}" for s in sections]) if sections else clean_full
        canonical = TextCleaner.canonical_fingerprint_text(combined_text)
        content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        return IngestedDocument(
            doc_id=filepath.stem,
            title=title,
            doc_type=doc_type,
            version_date=version_date,
            source_file=str(filepath),
            file_format="md",
            content_hash=content_hash,
            clean_text=combined_text,
            sections=sections,
            raw_char_count=len(raw_text),
            clean_char_count=len(combined_text),
            token_count=count_tokens(combined_text),
        )


class HTMLParser:
    """
    Парсер документів у форматі HTML (.html), стійкий до «дикої» верстки реальних сторонніх сайтів
    (NIST, GDPR-info, портальні сторінки) та портального шуму:
    - видалення скриптів, стилів, навігації, футерів, коментарів;
    - евристичне відсікання блоків із надмірною щільністю посилань (link-density boilerplate filtering: Table of Contents / меню);
    - підтримка як семантичних `<section>`, так і плоского потоку заголовків `<h2>/<h3>` у реальних веб-документах.
    """

    NOISE_SELECTORS = [
        "script", "style", "nav", "footer", "aside", "noscript", "iframe", "svg", "form", "button"
    ]
    NOISE_CLASS_PATTERNS = re.compile(
        r'(?:cookie|banner|breadcrumb|sidebar|toc-widget|table-of-contents|share-bar|print-only|ads|newsletter|modal|popup|menu|pagination)',
        re.IGNORECASE,
    )

    @staticmethod
    def _table_to_markdown(table_tag) -> str:
        """Перетворює HTML-таблицю на структурований текстовий/Markdown блок зі збереженням колонок."""
        rows_out = []
        for tr in table_tag.find_all("tr"):
            cells = [
                re.sub(r'\s+', ' ', cell.get_text(" ", strip=True))
                for cell in tr.find_all(["th", "td"])
            ]
            if any(cells):
                rows_out.append(" | ".join(cells))
        return "\n".join(rows_out)

    @staticmethod
    def _is_high_link_density_boilerplate(tag) -> bool:
        """Універсальний детектор навігаційних/TOC блоків сторонніх сайтів за часткою тексту всередині <a>."""
        if tag.name not in ("div", "ul", "ol"):
            return False
        links = tag.find_all("a")
        if len(links) < 6:
            return False
        total_text_len = len(tag.get_text(" ", strip=True))
        if total_text_len == 0 or total_text_len > 6000:
            return False
        link_text_len = sum(len(a.get_text(" ", strip=True)) for a in links)
        return (link_text_len / max(1, total_text_len)) >= 0.78

    @classmethod
    def _extract_section_content(cls, container) -> str:
        """Витягує чистий текст секції зі збереженням списків, таблиць та визначень без дублювання вкладених тегів."""
        parts: List[str] = []
        for elem in container.find_all(["p", "li", "table", "dl", "blockquote", "pre"], recursive=True):
            if elem.name != "table" and elem.find_parent("table") is not None:
                continue
            if elem.name == "p" and elem.find_parent(["li", "blockquote"]) is not None:
                continue

            if elem.name == "table":
                tbl_txt = cls._table_to_markdown(elem)
                if tbl_txt:
                    parts.append(tbl_txt)
            elif elem.name == "dl":
                dl_items = []
                for dt, dd in zip(elem.find_all("dt"), elem.find_all("dd")):
                    dl_items.append(f"- {dt.get_text(' ', strip=True)}: {dd.get_text(' ', strip=True)}")
                if dl_items:
                    parts.append("\n".join(dl_items))
            elif elem.name == "li":
                li_txt = elem.get_text(" ", strip=True)
                if li_txt:
                    parts.append(f"- {li_txt}")
            else:
                txt = elem.get_text(" ", strip=True)
                if txt:
                    parts.append(txt)

        if not parts:
            parts.append(container.get_text(" ", strip=True))
        return TextCleaner.clean("\n".join(parts))

    @classmethod
    def _extract_sections_by_headings_flow(cls, root_node, doc_title: str) -> List[DocumentSection]:
        """Універсальна сегментація «дикого» HTML за потоком заголовків h2/h3 (NIST SP 800-63B, GDPR-info, EUR-Lex)."""
        sections: List[DocumentSection] = []
        cur_title = doc_title or "Основний зміст"
        cur_parts: List[str] = []
        skip_section = False

        noise_heading_re = re.compile(r'^(?:table of contents|contents|logo|cta|navigation|search|share)$', re.I)

        def flush():
            nonlocal cur_parts
            if cur_parts and not skip_section:
                sec_txt = TextCleaner.clean("\n".join(cur_parts))
                if sec_txt and len(sec_txt) >= 25:
                    sections.append(DocumentSection(title=cur_title, text=sec_txt))
            cur_parts = []

        for elem in root_node.find_all(["h2", "h3", "p", "li", "table", "blockquote", "pre"], recursive=True):
            if elem.name not in ("h2", "h3", "table") and elem.find_parent("table") is not None:
                continue
            if elem.name == "p" and elem.find_parent(["li", "blockquote"]) is not None:
                continue

            if elem.name in ("h2", "h3"):
                h_txt = re.sub(r'\s+', ' ', elem.get_text(" ", strip=True)).strip()
                if not h_txt:
                    continue
                flush()
                cur_title = h_txt
                skip_section = bool(noise_heading_re.match(h_txt))
                continue

            if skip_section:
                continue

            if elem.name == "table":
                t_md = cls._table_to_markdown(elem)
                if t_md:
                    cur_parts.append(t_md)
            elif elem.name == "li":
                li_t = elem.get_text(" ", strip=True)
                if li_t:
                    cur_parts.append(f"- {li_t}")
            else:
                p_t = elem.get_text(" ", strip=True)
                if p_t:
                    cur_parts.append(p_t)

        flush()
        return sections

    @classmethod
    def parse(cls, filepath: Path) -> IngestedDocument:
        raw_text = filepath.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(raw_text, "html.parser")

        # 1. Видалення HTML-коментарів
        for comment in soup.find_all(string=lambda t: isinstance(t, Comment)):
            comment.extract()

        # 2. Видалення шумових тегів
        for tag in soup(cls.NOISE_SELECTORS):
            tag.decompose()

        # 3. Видалення портальних віджетів та навігаційних списків за класами/ролями та link-density
        for tag in list(soup.find_all(True)):
            if tag.attrs is None:
                continue
            cls_attr = " ".join(tag.get("class", [])) if isinstance(tag.get("class"), list) else str(tag.get("class", ""))
            id_attr = str(tag.get("id", ""))
            role_attr = str(tag.get("role", ""))
            if (
                cls.NOISE_CLASS_PATTERNS.search(cls_attr)
                or cls.NOISE_CLASS_PATTERNS.search(id_attr)
                or role_attr.lower() in ("navigation", "banner", "complementary", "contentinfo")
                or cls._is_high_link_density_boilerplate(tag)
            ):
                if tag.name in ("header", "div") and tag.find("h1"):
                    continue
                tag.decompose()

        title = filepath.stem.replace("_", " ").title()
        h1_tag = soup.find("h1")
        if soup.title and soup.title.string:
            raw_title = soup.title.string.strip()
            title = re.sub(
                r'\s*(?:\||–|-)\s*(?:FinTech Compliance Portal|DocAI Wiki|Official Registry|General Data Protection Regulation \(GDPR\)).*$',
                '',
                raw_title,
                flags=re.I,
            ).strip()
        elif h1_tag:
            title = h1_tag.get_text(" ", strip=True)

        meta_type = soup.find("meta", attrs={"name": "doc-type"})
        if meta_type and meta_type.get("content"):
            doc_type = meta_type["content"].strip()
        elif "gdpr" in filepath.stem.lower() or "regulation" in title.lower():
            doc_type = "regulation"
        elif "nist" in filepath.stem.lower() or "rfc" in filepath.stem.lower() or "standard" in title.lower():
            doc_type = "standard"
        else:
            doc_type = "document"

        meta_date = (
            soup.find("meta", attrs={"name": "version-date"})
            or soup.find("meta", attrs={"property": "article:modified_time"})
            or soup.find("meta", attrs={"name": "dcterms.issued"})
        )
        if meta_date and meta_date.get("content"):
            version_date = meta_date["content"].strip()[:10]
        else:
            head_txt = soup.get_text(" ", strip=True)[:1500]
            m_iso = re.search(r'\b(20[12]\d-[01]\d-[0-3]\d)\b', head_txt)
            m_year = re.search(r'\b(201[6-9]|202[0-6])\b', head_txt)
            version_date = m_iso.group(1) if m_iso else (f"{m_year.group(1)}-01-01" if m_year else "unknown")

        sections: List[DocumentSection] = []
        explicit_sections = [s for s in soup.find_all("section") if not s.find("section")]

        if len(explicit_sections) >= 2:
            for s in explicit_sections:
                h = s.find(["h2", "h3", "h4"])
                sec_title = h.get_text(" ", strip=True) if h else "Розділ"
                if h:
                    h.extract()
                sec_text = cls._extract_section_content(s)
                if sec_text:
                    sections.append(DocumentSection(title=sec_title, text=sec_text))
        else:
            root_container = soup.find("main") or soup.find("article") or soup.body or soup
            sections = cls._extract_sections_by_headings_flow(root_container, title)
            if not sections:
                body_text = TextCleaner.clean(root_container.get_text(" "))
                sections.append(DocumentSection(title=title, text=body_text))

        combined_text = "\n\n".join([f"{s.title}:\n{s.text}" for s in sections])
        canonical = TextCleaner.canonical_fingerprint_text(combined_text)
        content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        return IngestedDocument(
            doc_id=filepath.stem,
            title=title,
            doc_type=doc_type,
            version_date=version_date,
            source_file=str(filepath),
            file_format="html",
            content_hash=content_hash,
            clean_text=combined_text,
            sections=sections,
            raw_char_count=len(raw_text),
            clean_char_count=len(combined_text),
            token_count=count_tokens(combined_text),
        )


class PDFParser:
    """
    Парсер багатосторінкових документів PDF (.pdf), адаптований як під внутрішні документи,
    так і під справжні офіційні публікації сторонніх регуляторів (ICAO Doc 9303, FinCEN CDD Rule FAQs):
    - вилучення метаданих із PDF Dictionary (`/Title`, `/ModDate`, `/CreationDate`) та титульних аркушів;
    - автоматичний пропуск сторінок змісту (`TABLE OF CONTENTS` / `CONTENTS` з пунктирними лідерами);
    - фільтрація повторюваних колонтитулів і окремих номерів сторінок;
    - розпізнавання різноманітних схем заголовків (`1. SCOPE`, `3.2.1 ...`, `Question 1: ...`, `Section IV`, `Стаття 20`).
    """

    @staticmethod
    def _is_toc_page(page_text: str) -> bool:
        upper = page_text.upper()
        dotted_lines = len(re.findall(r'(?:\.\s*){6,}\d+', page_text))
        if ("CONTENTS" in upper or "ЗМІСТ" in upper) and dotted_lines >= 3:
            return True
        return dotted_lines >= 8

    @staticmethod
    def _strip_repeating_running_headers(raw_pages: List[str]) -> List[str]:
        if len(raw_pages) < 2:
            return raw_pages

        edge_counts: Dict[str, int] = {}
        page_lines_list: List[List[str]] = []
        for p in raw_pages:
            lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
            page_lines_list.append(lines)
            candidates = set()
            if lines:
                candidates.add(re.sub(r'\d+', '#', lines[0]))
                candidates.add(re.sub(r'\d+', '#', lines[-1]))
            if len(lines) > 2:
                candidates.add(re.sub(r'\d+', '#', lines[1]))
            for c in candidates:
                if len(c) >= 4:
                    edge_counts[c] = edge_counts.get(c, 0) + 1

        repeating_patterns = {pat for pat, cnt in edge_counts.items() if cnt >= 2}

        cleaned_pages: List[str] = []
        for lines in page_lines_list:
            filtered: List[str] = []
            for l_idx, ln in enumerate(lines):
                is_edge = l_idx in (0, 1, len(lines) - 1, len(lines) - 2)
                if is_edge and re.fullmatch(r'(?:\d{1,4}|\d{1,2}-\d{1,3}|[ivxlcdmIVXLCDM]{1,6})', ln):
                    continue
                norm = re.sub(r'\d+', '#', ln)
                if is_edge and norm in repeating_patterns:
                    continue
                filtered.append(ln)
            cleaned_pages.append("\n".join(filtered))
        return cleaned_pages

    @staticmethod
    def _parse_pdf_metadata_date(meta: dict) -> Optional[str]:
        for key in ("/ModDate", "/CreationDate"):
            val = str(meta.get(key, "") or "")
            m = re.search(r'D:(\d{4})(\d{2})(\d{2})', val)
            if m:
                return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        return None

    @classmethod
    def parse(cls, filepath: Path) -> IngestedDocument:
        reader = PdfReader(str(filepath))
        pdf_meta = dict(reader.metadata or {})
        raw_pages = []
        content_pages = []
        for page in reader.pages:
            t = page.extract_text()
            if t and t.strip():
                raw_pages.append(t)
                if not cls._is_toc_page(t):
                    content_pages.append(t)

        if not content_pages:
            content_pages = raw_pages

        raw_text = "\n\n".join(raw_pages)
        stripped_pages = cls._strip_repeating_running_headers(content_pages)
        clean_full = TextCleaner.clean("\n\n".join(stripped_pages))

        lines = [ln.strip() for ln in clean_full.split("\n") if ln.strip()]
        title = filepath.stem.replace("_", " ").title()
        doc_type = "standard"
        version_date = cls._parse_pdf_metadata_date(pdf_meta) or "unknown"

        if "fincen" in filepath.stem.lower() or "aml" in filepath.stem.lower() or "law" in filepath.stem.lower():
            doc_type = "regulation"

        meta_line_idx = -1
        for idx, l in enumerate(lines[:10]):
            if "Type:" in l and "Date:" in l:
                meta_line_idx = idx
                m_type = re.search(r'Type:\s*([^\s\|]+)', l)
                m_date = re.search(r'Date:\s*([0-9]{4}-[0-9]{2}-[0-9]{2}|[^\s\|]+)', l)
                if m_type:
                    doc_type = m_type.group(1).strip()
                if m_date:
                    version_date = m_date.group(1).strip()
                break

        if meta_line_idx > 0:
            title = " ".join(lines[:meta_line_idx]).strip()
            body_start_idx = meta_line_idx + 1
        else:
            meta_title = str(pdf_meta.get("/Title", "") or "").strip()
            subject_lines = [l for l in lines[:12] if l.lower().startswith(("subject:", "part ", "doc 9303"))]
            if subject_lines:
                idx0 = lines.index(subject_lines[0])
                title_candidates = [lines[i] for i in range(idx0, min(len(lines), idx0 + 3)) if not lines[i].startswith("_")]
                title = " — ".join(title_candidates).replace("Subject: ", "").strip()
                body_start_idx = 0
            elif meta_title and len(meta_title) >= 8:
                title = meta_title
                body_start_idx = 0
            elif lines:
                title = lines[0].strip()
                body_start_idx = 1
            else:
                body_start_idx = 0

        sections: List[DocumentSection] = []
        current_title = "Front Matter & Overview" if body_start_idx == 0 else "Вступ"
        current_lines: List[str] = []

        section_header_pattern = re.compile(
            r'^(?:'
            r'(?:\d+\.\s+)'
            r'|(?:\d+\.\d+(?:\.\d+)?\.?\s+)'
            r'|(?:Question\s+\d+\s*:\s*)'
            r'|(?:Section\s+[IVX0-9]+\.?\s+)'
            r'|(?:Chapter\s+[IVX0-9]+\.?\s+)'
            r'|(?:Part\s+[IVX0-9]+\.?\s+)'
            r'|(?:Annex\s+[A-Z0-9]+\.?\s+)'
            r'|(?:Appendix\s+[A-Z0-9]+\.?\s+)'
            r'|(?:Розділ\s+[IVX0-9]+\.?\s+)'
            r'|(?:Стаття\s+\d+\.?\s+)'
            r')[A-ZА-ЯЇІЄҐ][A-Za-zА-Яа-яЇїІіЄєҐґ0-9\s,\-\(\)/:&\'’“”"№\?]+$'
        )

        for line in lines[body_start_idx:]:
            l_str = line.strip()
            if "Type:" in l_str and "Date:" in l_str:
                continue
            if re.fullmatch(r'_{5,}|-{5,}', l_str):
                continue

            is_question_hdr = l_str.startswith("Question ") and ":" in l_str and len(l_str) <= 125
            is_std_hdr = (
                len(l_str) <= 115
                and bool(section_header_pattern.match(l_str))
                and not l_str.endswith(".")
                and not (re.match(r'^\d+\s+[A-Z]', l_str) and "," in l_str and not re.match(r'^\d+\.\s', l_str))
            )

            if is_question_hdr or is_std_hdr:
                if current_lines:
                    sec_text = "\n".join(current_lines).strip()
                    if sec_text:
                        sections.append(DocumentSection(title=current_title, text=sec_text))
                    current_lines = []
                current_title = l_str
                continue

            current_lines.append(line)

        if current_lines:
            sec_text = "\n".join(current_lines).strip()
            if sec_text:
                sections.append(DocumentSection(title=current_title, text=sec_text))

        combined_text = "\n\n".join([f"{s.title}:\n{s.text}" for s in sections]) if sections else clean_full
        canonical = TextCleaner.canonical_fingerprint_text(combined_text)
        content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        return IngestedDocument(
            doc_id=filepath.stem,
            title=title,
            doc_type=doc_type,
            version_date=version_date,
            source_file=str(filepath),
            file_format="pdf",
            content_hash=content_hash,
            clean_text=combined_text,
            sections=sections,
            raw_char_count=len(raw_text),
            clean_char_count=len(combined_text),
            token_count=count_tokens(combined_text),
        )


class IngestionPipeline:
    """
    Головний оркестратор ingestion: читання каталогу, очищення та дворівнева дедуплікація:
    1) Exact canonical SHA-256 hash (включно з крос-форматними дублікатами MD vs HTML vs PDF);
    2) Near-Duplicate Jaccard similarity на 3-грамах слів (поріг >= 0.88) для переформатованих копій.
    """

    def __init__(self, corpus_dir: Path, near_dup_threshold: float = 0.88):
        self.corpus_dir = Path(corpus_dir)
        self.near_dup_threshold = near_dup_threshold
        self.seen_hashes: Dict[str, str] = {}  # canonical_hash -> first_doc_id
        self.seen_shingles: Dict[str, Tuple[Set[str], str]] = {}  # doc_id -> (shingles, version_date)

    def _prioritize_files(self, files: List[Path]) -> List[Path]:
        """Сортує файли так, щоб оригінали індексувалися перед явними копіями/дзеркалами (duplicate_*, *_copy*, *_mirror*)."""
        def sort_key(p: Path) -> Tuple[int, str]:
            stem = p.stem.lower()
            is_mirror_name = (
                stem.startswith("duplicate_")
                or stem.endswith("_copy")
                or stem.endswith("_mirror")
                or "_duplicate" in stem
                or "_reformatted" in stem
            )
            return (1 if is_mirror_name else 0, p.name)

        return sorted(files, key=sort_key)

    def _find_near_duplicate(self, doc: IngestedDocument) -> Optional[Tuple[str, float]]:
        shingles = TextCleaner.word_shingles(doc.clean_text, k=3)
        if len(shingles) < 15:
            return None

        best_id: Optional[str] = None
        best_sim = 0.0
        for orig_id, (orig_shingles, orig_date) in self.seen_shingles.items():
            # Не зливаємо навмисні різні версії політик з різними роками (наприклад, 2023 vs 2025 для version conflict detection)
            if (
                doc.version_date != "unknown"
                and orig_date != "unknown"
                and doc.version_date != orig_date
            ):
                continue
            union_len = len(shingles | orig_shingles)
            if union_len == 0:
                continue
            sim = len(shingles & orig_shingles) / union_len
            if sim >= self.near_dup_threshold and sim > best_sim:
                best_sim = sim
                best_id = orig_id

        if best_id is not None:
            return best_id, round(best_sim, 4)
        return None

    def run(self) -> Tuple[List[IngestedDocument], List[dict]]:
        """
        Запускає ingestion по всіх файлах каталогу.
        Повертає список унікальних валідних документів та повний маніфест.
        """
        if not self.corpus_dir.exists():
            raise FileNotFoundError(f"Каталог корпусу не знайдено: {self.corpus_dir}")

        files = self._prioritize_files(list(self.corpus_dir.iterdir()))
        unique_documents: List[IngestedDocument] = []
        manifest: List[dict] = []

        for f in files:
            if f.name.startswith(".") or f.is_dir():
                continue

            doc: Optional[IngestedDocument] = None
            ext = f.suffix.lower()

            try:
                if ext == ".md":
                    doc = MarkdownParser.parse(f)
                elif ext in (".html", ".htm"):
                    doc = HTMLParser.parse(f)
                elif ext == ".pdf":
                    doc = PDFParser.parse(f)
                else:
                    logger.debug(f"Пропуск непідтримуваного формату: {f.name}")
                    continue
            except Exception as e:
                logger.error(f"Помилка парсингу {f.name}: {e}")
                continue

            if doc is None:
                continue

            # Рівень 1: Exact Canonical SHA-256 Deduplication
            if doc.content_hash in self.seen_hashes:
                original_id = self.seen_hashes[doc.content_hash]
                doc.is_duplicate = True
                doc.duplicate_of = original_id
                doc.duplicate_type = "exact_canonical_sha256"
                doc.similarity_score = 1.0
                logger.info(f"⚠️ Виявлено точний канонічний дублікат: {doc.doc_id} (ідентичний до {original_id})")
            else:
                # Рівень 2: Near-Duplicate Shingle Jaccard Deduplication
                near_hit = self._find_near_duplicate(doc)
                if near_hit is not None:
                    original_id, sim_score = near_hit
                    doc.is_duplicate = True
                    doc.duplicate_of = original_id
                    doc.duplicate_type = "near_duplicate_shingles"
                    doc.similarity_score = sim_score
                    logger.info(
                        f"⚠️ Виявлено нечіткий дублікат (Jaccard={sim_score:.3f}): {doc.doc_id} (~ {original_id})"
                    )
                else:
                    self.seen_hashes[doc.content_hash] = doc.doc_id
                    self.seen_shingles[doc.doc_id] = (
                        TextCleaner.word_shingles(doc.clean_text, k=3),
                        doc.version_date,
                    )
                    unique_documents.append(doc)

            is_external_real = doc.doc_id.startswith("real_")
            manifest_entry = {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "file_format": doc.file_format,
                "doc_type": doc.doc_type,
                "version_date": doc.version_date,
                "source_file": doc.source_file,
                "origin": "external_official_source" if is_external_real else "synthetic_domain_corpus",
                "content_hash": doc.content_hash,
                "raw_char_count": doc.raw_char_count,
                "clean_char_count": doc.clean_char_count,
                "token_count": doc.token_count,
                "sections_count": len(doc.sections),
                "is_duplicate": doc.is_duplicate,
                "duplicate_of": doc.duplicate_of,
                "duplicate_type": doc.duplicate_type,
                "similarity_score": doc.similarity_score,
            }
            manifest.append(manifest_entry)

        return unique_documents, manifest
