import re
import unicodedata
from typing import List, Dict, Any


class TextCleaner:
    """
    Clean and normalize extracted text while preserving Markdown structural elements.
    Handles whitespace, newline normalizations, and Arabic/Persian character variants.
    """

    MARKDOWN_LINE_PATTERN = re.compile(
        r"^\s*(#{1,6}\s|[-*+]\s|\d+\.\s|>\s|\||```|~~~)"
    )

    def clean(self, text: str) -> str:
        if not text:
            return ""

        text = self.normalize_unicode(text)
        text = self.remove_control_characters(text)
        text = self.normalize_persian_characters(text)
        text = self.normalize_spaces(text)
        text = self.fix_line_breaks(text)
        text = self.normalize_blank_lines(text)

        return text.strip()

    def normalize_unicode(self, text: str) -> str:
        return unicodedata.normalize("NFC", text)

    def remove_control_characters(self, text: str) -> str:
        cleaned_chars = [
            char
            for char in text
            if not unicodedata.category(char).startswith("C")
            or char in ("\n", "\t", "\r")
        ]
        return "".join(cleaned_chars)

    def normalize_persian_characters(self, text: str) -> str:
        replacements = {
            "ي": "ی",
            "ى": "ی",
            "ك": "ک",
            "ة": "ه",
            "ۀ": "ه",
        }
        for old_char, new_char in replacements.items():
            text = text.replace(old_char, new_char)

        # Normalize repeated ZWNJ characters and surrounding spaces
        text = re.sub(r"[ ]*\u200c+[ ]*", "\u200c", text)
        return text

    def normalize_spaces(self, text: str) -> str:
        text = text.replace("\t", " ").replace("\u00a0", " ")
        text = re.sub(r"[ ]{2,}", " ", text)
        text = re.sub(r"[ ]+\n", "\n", text)
        text = re.sub(r"\n[ ]+", "\n", text)
        return text

    def fix_line_breaks(self, text: str) -> str:
        # Join words broken by a line-end hyphen
        text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)

        # Merge wrapped lines inside plain paragraphs while preserving Markdown structures
        lines = text.split("\n")
        merged_lines: List[str] = []
        in_code_block = False

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_code_block = not in_code_block
                merged_lines.append(line)
                continue

            if in_code_block or not stripped:
                merged_lines.append(line)
                continue

            if (
                merged_lines
                and merged_lines[-1].strip()
                and not self.MARKDOWN_LINE_PATTERN.match(line)
                and not self.MARKDOWN_LINE_PATTERN.match(merged_lines[-1])
            ):
                merged_lines[-1] = f"{merged_lines[-1].rstrip()} {stripped}"
            else:
                merged_lines.append(line)

        return "\n".join(merged_lines)

    def normalize_blank_lines(self, text: str) -> str:
        return re.sub(r"\n{3,}", "\n\n", text)


def clean_pages(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaner = TextCleaner()
    cleaned_pages = []

    for page_data in pages:
        cleaned_page = {
            "content": cleaner.clean(page_data.get("content", "")),
            "metadata": page_data.get("metadata", {}).copy(),
        }
        cleaned_pages.append(cleaned_page)

    return cleaned_pages