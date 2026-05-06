"""
VAKIL AI — Legal Document Loader
=================================
Accepts PDF (text + scanned), images (JPG/PNG), DOCX, and plain text.
Returns LegalDocument objects with page-level text and char offsets.
"""

import os, re, base64, hashlib, json, datetime
from pathlib import Path
from typing import Optional, List, Dict, Any

from src.schema import new_id
from src.legal_schema import LegalDocument, PageContent


# ── Text-based PDF extraction ──────────────────────────────────────────────────

def extract_text_pdf(file_path: str) -> LegalDocument:
    """Extract text from a text-based PDF using pypdf, preserving page numbers."""
    from pypdf import PdfReader

    reader = PdfReader(file_path)
    pages: List[PageContent] = []
    full_text = ""
    char_cursor = 0

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if not text:
            continue
        pc = PageContent(
            page_num=i + 1,
            text=text,
            char_start=char_cursor,
            char_end=char_cursor + len(text),
        )
        pages.append(pc)
        full_text += text + "\n"
        char_cursor += len(text) + 1

    content_hash = hashlib.sha256(full_text.encode()).hexdigest()[:16]
    doc_type = _classify_document(full_text[:2000])
    parties = _extract_parties(full_text)
    dates = _extract_dates(full_text)
    case_number = _extract_case_number(full_text)

    return LegalDocument(
        artifact_id=new_id("doc"),
        artifact_type="legal_pdf",
        source_id=os.path.basename(file_path),
        content_hash=content_hash,
        timestamp=dates[0] if dates else datetime.datetime.utcnow().isoformat() + "Z",
        author_id="",
        metadata={"filename": os.path.basename(file_path), "full_text_length": len(full_text)},
        document_type=doc_type,
        filed_by="",
        filing_date=dates[0] if dates else "",
        case_number=case_number,
        page_count=len(reader.pages),
        pages=[p.to_dict() for p in pages],
    )


# ── Scanned PDF / Image OCR via Claude Vision ──────────────────────────────────

def extract_scanned_pdf(file_path: str, api_key: str = None) -> LegalDocument:
    """OCR a scanned PDF by sending each page as a base64 image to Claude."""
    from pypdf import PdfReader
    import anthropic

    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY required for OCR extraction")

    client = anthropic.Anthropic(api_key=api_key)
    reader = PdfReader(file_path)
    pages: List[PageContent] = []
    full_text = ""
    char_cursor = 0
    doc_types = []
    all_parties = []
    all_dates = []
    all_claims = []

    for i, page in enumerate(reader.pages):
        # Render page to image using pypdf's image extraction
        # For scanned PDFs, we convert page to image
        image_b64 = _page_to_base64(page, i)

        if not image_b64:
            # Try extracting text directly as fallback
            text = page.extract_text() or ""
            if text.strip():
                pc = PageContent(
                    page_num=i + 1, text=text.strip(),
                    char_start=char_cursor, char_end=char_cursor + len(text.strip()),
                )
                pages.append(pc)
                full_text += text.strip() + "\n"
                char_cursor += len(text.strip()) + 1
            continue

        result = _ocr_with_claude(client, image_b64, i + 1)
        text = result.get("page_text", "")
        if not text.strip():
            continue

        pc = PageContent(
            page_num=i + 1, text=text,
            char_start=char_cursor, char_end=char_cursor + len(text),
        )
        pages.append(pc)
        full_text += text + "\n"
        char_cursor += len(text) + 1

        if result.get("document_type") and result["document_type"] != "unknown":
            doc_types.append(result["document_type"])
        all_parties.extend(result.get("parties_mentioned", []))
        all_dates.extend(result.get("dates_found", []))
        all_claims.extend(result.get("key_claims", []))

    content_hash = hashlib.sha256(full_text.encode()).hexdigest()[:16]
    case_number = _extract_case_number(full_text)
    primary_doc_type = doc_types[0] if doc_types else _classify_document(full_text[:2000])

    return LegalDocument(
        artifact_id=new_id("doc"),
        artifact_type="legal_pdf_scanned",
        source_id=os.path.basename(file_path),
        content_hash=content_hash,
        timestamp=all_dates[0] if all_dates else datetime.datetime.utcnow().isoformat() + "Z",
        author_id="",
        metadata={
            "filename": os.path.basename(file_path),
            "full_text_length": len(full_text),
            "claude_extracted_parties": list(set(all_parties)),
            "claude_key_claims": all_claims,
        },
        document_type=primary_doc_type,
        filed_by="",
        filing_date=all_dates[0] if all_dates else "",
        case_number=case_number,
        page_count=len(reader.pages),
        pages=[p.to_dict() for p in pages],
    )


def extract_image(file_path: str, api_key: str = None) -> LegalDocument:
    """OCR an image file (JPG/PNG) using Claude vision."""
    import anthropic

    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY required for OCR extraction")

    client = anthropic.Anthropic(api_key=api_key)

    with open(file_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode()

    ext = Path(file_path).suffix.lower()
    media_type = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"

    result = _ocr_with_claude(client, image_b64, 1, media_type=media_type)
    text = result.get("page_text", "")
    content_hash = hashlib.sha256(text.encode()).hexdigest()[:16]
    doc_type = result.get("document_type", "unknown")
    parties = result.get("parties_mentioned", [])
    dates = result.get("dates_found", [])
    case_number = _extract_case_number(text)

    pc = PageContent(page_num=1, text=text, char_start=0, char_end=len(text))

    return LegalDocument(
        artifact_id=new_id("doc"),
        artifact_type="legal_image",
        source_id=os.path.basename(file_path),
        content_hash=content_hash,
        timestamp=dates[0] if dates else datetime.datetime.utcnow().isoformat() + "Z",
        author_id="",
        metadata={
            "filename": os.path.basename(file_path),
            "claude_extracted_parties": parties,
            "claude_key_claims": result.get("key_claims", []),
        },
        document_type=doc_type,
        filed_by="",
        filing_date=dates[0] if dates else "",
        case_number=case_number,
        page_count=1,
        pages=[pc.to_dict()],
    )


# ── DOCX extraction ────────────────────────────────────────────────────────────

def extract_docx(file_path: str) -> LegalDocument:
    """Extract text from a .docx file using python-docx."""
    from docx import Document

    doc = Document(file_path)
    pages: List[PageContent] = []
    full_text = ""
    char_cursor = 0

    for i, para in enumerate(doc.paragraphs):
        text = para.text.strip()
        if not text:
            continue
        pc = PageContent(
            page_num=i + 1,
            text=text,
            char_start=char_cursor,
            char_end=char_cursor + len(text),
        )
        pages.append(pc)
        full_text += text + "\n"
        char_cursor += len(text) + 1

    content_hash = hashlib.sha256(full_text.encode()).hexdigest()[:16]
    doc_type = _classify_document(full_text[:2000])
    parties = _extract_parties(full_text)
    dates = _extract_dates(full_text)
    case_number = _extract_case_number(full_text)

    return LegalDocument(
        artifact_id=new_id("doc"),
        artifact_type="legal_docx",
        source_id=os.path.basename(file_path),
        content_hash=content_hash,
        timestamp=dates[0] if dates else datetime.datetime.utcnow().isoformat() + "Z",
        author_id="",
        metadata={"filename": os.path.basename(file_path), "full_text_length": len(full_text)},
        document_type=doc_type,
        filed_by="",
        filing_date=dates[0] if dates else "",
        case_number=case_number,
        page_count=len(pages),
        pages=[p.to_dict() for p in pages],
    )


# ── Plain text extraction ──────────────────────────────────────────────────────

def extract_text(file_path: str) -> LegalDocument:
    """Load a plain text file."""
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    content_hash = hashlib.sha256(text.encode()).hexdigest()[:16]
    doc_type = _classify_document(text[:2000])
    parties = _extract_parties(text)
    dates = _extract_dates(text)
    case_number = _extract_case_number(text)

    pc = PageContent(page_num=1, text=text, char_start=0, char_end=len(text))

    return LegalDocument(
        artifact_id=new_id("doc"),
        artifact_type="legal_text",
        source_id=os.path.basename(file_path),
        content_hash=content_hash,
        timestamp=dates[0] if dates else datetime.datetime.utcnow().isoformat() + "Z",
        author_id="",
        metadata={"filename": os.path.basename(file_path), "full_text_length": len(text)},
        document_type=doc_type,
        filed_by="",
        filing_date=dates[0] if dates else "",
        case_number=case_number,
        page_count=1,
        pages=[pc.to_dict()],
    )


# ── Unified loader ─────────────────────────────────────────────────────────────

def load_legal_document(file_path: str, api_key: str = None) -> LegalDocument:
    """Route to the correct extractor based on file extension."""
    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        # Try text extraction first, fall back to OCR
        try:
            doc = extract_text_pdf(file_path)
            # If very little text extracted, it's probably scanned
            total_text = sum(len(p.get("text", "")) for p in doc.pages)
            if total_text < 50 and doc.page_count > 0:
                return extract_scanned_pdf(file_path, api_key)
            return doc
        except Exception:
            return extract_scanned_pdf(file_path, api_key)
    elif ext in (".jpg", ".jpeg", ".png"):
        return extract_image(file_path, api_key)
    elif ext == ".docx":
        return extract_docx(file_path)
    elif ext in (".txt", ".text"):
        return extract_text(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ── Internal helpers ───────────────────────────────────────────────────────────

def _page_to_base64(page, page_num: int) -> Optional[str]:
    """Try to convert a PDF page to a base64-encoded image."""
    try:
        # Try extracting images from the page
        for image in page.images:
            return base64.b64encode(image.data).decode()
    except Exception:
        pass

    # If no embedded images, we can't render without a PDF renderer
    # Return None — caller should fall back to text extraction
    return None


def _ocr_with_claude(client, image_b64: str, page_num: int, media_type: str = "image/png") -> dict:
    """Send an image to Claude for OCR and structured extraction."""
    prompt = """You are extracting text and metadata from an Indian court/legal document page.
Return ONLY valid JSON (no preamble, no markdown fences) with this structure:
{
  "page_text": "full extracted text from this page",
  "document_type": "affidavit|court_order|judgment|hearing_notes|submission|evidence|unknown",
  "dates_found": ["ISO date if found"],
  "parties_mentioned": ["list of person/organization names"],
  "key_claims": ["brief list of main assertions in this page"]
}
Extract all text faithfully. Preserve paragraph structure."""

    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_b64,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        text = response.content[0].text.strip()
        # Strip markdown fences if present
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        return json.loads(text)
    except Exception as e:
        print(f"  OCR error on page {page_num}: {e}")
        return {"page_text": "", "document_type": "unknown", "dates_found": [],
                "parties_mentioned": [], "key_claims": []}


def _classify_document(text_sample: str) -> str:
    """Classify document type from text content."""
    text_lower = text_sample.lower()
    # Check strong indicators first (these rarely appear in other doc types)
    if any(kw in text_lower for kw in ["judgment", "judgement", "reserved for judgment"]):
        return "judgment"
    # Court order: check if it has ORDER header + direction keywords
    has_order_header = bool(re.search(r'^\s*ORDER\s*$', text_sample, re.MULTILINE))
    has_direction = any(kw in text_lower for kw in ["directed that", "court directs", "court hereby", "order dated"])
    if has_order_header or (has_direction and any(kw in text_lower for kw in ["coram", "order", "list on"])):
        return "court_order"
    if any(kw in text_lower for kw in ["affidavit", "verified on oath", "sworn statement"]):
        return "affidavit"
    if any(kw in text_lower for kw in ["deponent", "deposes and says"]) and "order" not in text_lower[:200]:
        return "affidavit"
    if any(kw in text_lower for kw in ["hearing", "next date of hearing", "bench", "list on"]):
        return "hearing_notes"
    if any(kw in text_lower for kw in ["submitted that", "humble submission", "most respectfully"]):
        return "submission"
    if any(kw in text_lower for kw in ["exhibit", "annexure", "mark for identification"]):
        return "evidence"
    return "unknown"


def _extract_parties(text: str) -> List[str]:
    """Extract party names from legal text."""
    parties = set()
    # Pattern: "X vs Y", "X v. Y", "X versus Y", "X ... Respondent", "X ... Petitioner"
    vs_pattern = re.compile(r'([A-Z][A-Za-z\s\.]+?)\s+(?:vs?\.?|versus)\s+([A-Z][A-Za-z\s\.]+)', re.IGNORECASE)
    for m in vs_pattern.finditer(text[:2000]):
        parties.add(m.group(1).strip())
        parties.add(m.group(2).strip())

    # Pattern: "Petitioner: X", "Respondent: Y", "Plaintiff: X", "Defendant: Y"
    role_pattern = re.compile(r'(?:Petitioner|Respondent|Plaintiff|Defendant|Appellant)\s*[:\d]*\s*([A-Z][A-Za-z\s\.]{3,50})')
    for m in role_pattern.finditer(text[:3000]):
        parties.add(m.group(1).strip())

    return list(parties)


def _extract_dates(text: str) -> List[str]:
    """Extract ISO dates from legal text."""
    dates = []
    # DD.MM.YYYY, DD/MM/YYYY, DD-MM-YYYY
    for m in re.finditer(r'(\d{1,2})[./-](\d{1,2})[./-](\d{4})', text):
        d, mo, y = m.group(1), m.group(2), m.group(3)
        try:
            dates.append(f"{y}-{int(mo):02d}-{int(d):02d}")
        except ValueError:
            pass
    # DDth Month YYYY
    month_map = {"january": "01", "february": "02", "march": "03", "april": "04",
                 "may": "05", "june": "06", "july": "07", "august": "08",
                 "september": "09", "october": "10", "november": "11", "december": "12"}
    for m in re.finditer(r'(\d{1,2})(?:st|nd|rd|th)?\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})', text, re.IGNORECASE):
        d, mo_name, y = m.group(1), m.group(2).lower(), m.group(3)
        mo = month_map.get(mo_name, "01")
        try:
            dates.append(f"{y}-{mo}-{int(d):02d}")
        except ValueError:
            pass
    return dates


def _extract_case_number(text: str) -> str:
    """Extract case number from legal text."""
    # Common Indian case number patterns
    patterns = [
        r'(?:Case|Suit|Petition|Appeal|Writ)[\s]*(?:No\.?|Number)[\s:]*(\S+/\d{4})',
        r'([A-Z]{2,5}/\d{1,4}/\d{4})',
        r'(?:C\.?A\.?|S\.?L\.?P\.?|W\.?P\.?|I\.?A\.?|O\.?S\.?|R\.?C\.?)\s*No\.?\s*(\d+/\d{4})',
        r'(\d{4}/\d{4})',
    ]
    for pattern in patterns:
        m = re.search(pattern, text[:3000], re.IGNORECASE)
        if m:
            return m.group(1) if "/" in m.group(0) else m.group(0)
    return ""
