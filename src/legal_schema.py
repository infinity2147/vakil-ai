"""
Legal schema extensions for VAKIL AI.
Extends the Layer10 schema with legal document types.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, List, Dict, Any
import datetime

from src.schema import Artifact, new_id


@dataclass
class PageContent:
    page_num: int
    text: str
    char_start: int
    char_end: int

    def to_dict(self):
        return asdict(self)


@dataclass
class LegalDocument(Artifact):
    """Extends Artifact with legal document metadata."""
    document_type: str = "unknown"        # affidavit|court_order|judgment|hearing_notes|submission|evidence|unknown
    filed_by: str = ""
    filing_date: str = ""                 # ISO date
    case_number: str = ""
    page_count: int = 0
    pages: List[Dict[str, Any]] = field(default_factory=list)   # serialized PageContent

    def to_dict(self):
        d = asdict(self)
        return d
