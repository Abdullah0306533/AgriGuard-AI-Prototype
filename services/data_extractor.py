"""PDF extraction utilities for building the wheat disease knowledge base."""

from llama_index.core import Document
from llama_index.core.readers.base import BaseReader
import numpy as np
import fitz
from paddleocr import PaddleOCR
from pathlib import Path


class HybridPDFReader(BaseReader):
    """Read PDF pages with native text extraction and OCR fallback."""

    def __init__(self):
        super().__init__()
        # OCR is initialized once per reader because model startup is expensive.
        self.ocr = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            lang="en",
            device="cpu",
        )

    def load_data(self, path: str | Path) -> list[Document]:
        """Load a PDF into page-level LlamaIndex documents."""

        file_name = Path(path).name
        documents = []
        with fitz.open(path) as doc:
            for page_number, page in enumerate(doc, start=1):
                text = self._extract_text(page)
                if self._needs_ocr(text):
                    text = self._ocr_page(page)
                metadata = {"page_number": page_number, "file_name": file_name}
                documents.append(
                    self._page_to_document(text, metadata=metadata))
        return documents

    def _extract_text(self, page: fitz.Page) -> str:
        """Extract embedded text from a PDF page."""
        return page.get_text()

    def _needs_ocr(self, text):
        """Decide whether a page needs OCR because embedded text is sparse."""
        needs = len(text.strip()) < 50
        print(f"OCR? {needs}")
        return needs

    def _ocr_page(self, page: fitz.Page) -> str:
        """Render a PDF page and extract text with PaddleOCR."""
        pixmap = page.get_pixmap(dpi=300, colorspace=fitz.csRGB)

        img_array = np.frombuffer(pixmap.samples, dtype=np.uint8)
        img_array = img_array.reshape(pixmap.height, pixmap.width, 3)
        img_bgr = img_array[:, :, ::-1]

        result = self.ocr.ocr(img_bgr)

        text_lines = []
        for res in result:
            text_lines.extend(res["rec_texts"])
        print("text found : ","\n".join(text_lines))
        return "\n".join(text_lines)


    def _page_to_document(self, text, metadata: dict) -> Document:
        """Convert extracted page text and metadata into a LlamaIndex document."""
        doc_id = f"{metadata['file_name']}::page_{metadata['page_number']}"
        return Document(
            text=text,
            metadata=metadata,
            id_=doc_id,
        )
