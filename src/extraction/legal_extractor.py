"""
VAKIL AI — Legal Claim Extractor
==================================
Extracts typed legal claims from court documents using both regex (fast,
deterministic) and Claude API (high recall on messy legal text).

Extends the Layer10 extractor — does not modify it.
"""

import re, json, hashlib, uuid, datetime, os
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from schema import (
    Entity, Claim, Relation, Artifact, EvidencePointer, MemoryGraph,
    EntityType, ClaimType, RelationType, ValidityStatus, new_id
)
from legal_schema import LegalDocument

EXTRACTOR_VER = "v1.0.0-legal"
SCHEMA_VER = "2026-05-legal-v1"

# ── Regex pattern banks for legal text ─────────────────────────────────────────

COURT_ORDER_PATTERNS = [
    r"(directed|ordered|held that|disposed of|adjourned to|next date[^.]{0,30})\s+(.{10,150}?)(?:\.|$)",
    r"court (?:directs|orders|holds)\s+(.{10,150}?)(?:\.|$)",
    r"the (?:hon'ble )?court (?:is )?pleased to (?:direct|order|grant)\s+(.{10,150}?)(?:\.|$)",
]

JUDICIAL_OBSERVATION_PATTERNS = [
    r"(?:court|bench|hon'ble court) (?:observed|noted|remarked|was of the view)\s+(.{10,150}?)(?:\.|$)",
    r"it (?:appears|seems) that\s+(.{10,150}?)(?:\.|$)",
    r"the (?:hon'ble )?(?:court|bench) is prima facie (?:of the opinion|satisfied)\s+(.{10,150}?)(?:\.|$)",
]

DATE_CLAIM_PATTERNS = [
    r"(.{5,50}?)\s+(?:on|dated|in)\s+(\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{2,4})",
    r"(?:purchased|sold|entered into|executed|signed|registered|completed)\s+(?:on|dated|in)\s+(.{5,80}?)",
]

LAWYER_PROMISE_PATTERNS = [
    r"(?:will file|shall submit|to be placed on record by|undertakes to|will place on record)\s+(.{10,150}?)(?:\.|$)",
    r"(?:learned counsel|advocate|counsel for .+?) (?:states|submits|undertakes) (?:that )?(?:he|she|they) (?:will|shall)\s+(.{10,150}?)(?:\.|$)",
    r"(?:time is sought|time sought|seek time) (?:to|for)\s+(.{10,100}?)(?:\.|$)",
]

FACTUAL_ASSERTION_PATTERNS = [
    r"(?:deponent|affiant) (?:states|says|submits|avers|declares)\s+(.{10,150}?)(?:\.|$)",
    r"(?:it is (?:submitted|stated|averred) that)\s+(.{10,150}?)(?:\.|$)",
    r"(?:the fact is|i(?:hereby)? state (?:on oath|under oath) that)\s+(.{10,150}?)(?:\.|$)",
    r"(?:it is a fact that|it is correct that)\s+(.{10,150}?)(?:\.|$)",
]

EVIDENCE_SUBMITTED_PATTERNS = [
    r"(?:marked as exhibit|placed on record|filed as|annexed as|annexure)\s+(.{5,100}?)(?:\.|$)",
    r"(?:document|receipt|agreement|deed|certificate) (?:marked|filed|produced)\s+(.{5,100}?)(?:\.|$)",
]

LEGAL_ARGUMENT_PATTERNS = [
    r"(?:it is (?:humbly )?contended|argued|submitted) (?:by|on behalf of) .{3,30}? that\s+(.{10,150}?)(?:\.|$)",
    r"(?:the (?:petitioner|respondent|plaintiff|defendant|appellant) (?:contends|argues|submits))\s+(.{10,150}?)(?:\.|$)",
]


# ── Entity extraction helpers ──────────────────────────────────────────────────

def extract_legal_entities(text: str, doc: LegalDocument, graph: MemoryGraph):
    """Extract JUDGE, PARTY, LAWYER, COURT, SECTION entities from legal text."""

    # Judges — precise patterns only
    judge_patterns = [
        r'CORAM:\s*HON\'BLE\s+(?:MR\.?\s+|MS\.?\s+)?JUSTICE\s+([A-Z][A-Za-z\.]+(?:\s+[A-Z][A-Za-z\.]+)?)',
        r'\((?:Mr\.?|Ms\.?)\s*Justice\s+([A-Z][A-Za-z\.]+(?:\s+[A-Z][A-Za-z\.]+)?)\)',
        r'HON\'BLE\s+(?:MR\.?\s+|MS\.?\s+)?JUSTICE\s+([A-Z][A-Za-z\.]+(?:\s+[A-Z][A-Za-z\.]+)?)',
    ]
    for pattern in judge_patterns:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            name = re.sub(r'\s+', ' ', m.group(1)).strip()
            words = name.split()
            # Validate: judge name should be 1-3 words, alphabetic or initials (A.K.)
            if 1 <= len(words) <= 3 and all(w.replace('.', '').isalpha() for w in words) and len(name) > 3:
                _ensure_entity(graph, name, EntityType.JUDGE, [])

    # Parties from Claude-extracted metadata
    parties_from_meta = doc.metadata.get("claude_extracted_parties", [])
    for party_name in parties_from_meta:
        if len(party_name) > 2:
            _ensure_entity(graph, party_name.strip(), EntityType.PARTY, [])

    # Common false positives to filter
    _STOP_WORDS = {"india", "others", "state", "the state", "union", "and others",
                    "respondent", "petitioner", "plaintiff", "defendant", "appellant",
                    "union of india", "government", "the government", "central government",
                    "federal", "republic", "democratic", "socialist", "secular"}

    # Parties from document header (X vs Y pattern)
    header_text = text[:1000]
    vs_pattern = re.compile(
        r'(?:(?:Shri|Smt|Ms|Mr|Mrs)\.?\s+)?([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)\s+(?:vs?\.?|versus)\s+(?:(?:Shri|Smt|Ms|Mr|Mrs)\.?\s+)?([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)',
    )
    for m in vs_pattern.finditer(header_text):
        for g in [m.group(1).strip(), m.group(2).strip()]:
            if len(g) > 3 and g.lower() not in _STOP_WORDS:
                _ensure_entity(graph, g, EntityType.PARTY, [])

    # Parties from "Shri Name ..... Petitioner/Respondent" patterns
    role_name_pattern = re.compile(
        r'(?:Shri|Smt|Smt\.?|Ms\.?|Mr\.?|Mrs\.?)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)\s*\.{3,}\s*(?:Petitioner|Respondent|Plaintiff|Defendant)',
    )
    for m in role_name_pattern.finditer(text[:2000]):
        name = m.group(1).strip()
        if len(name) > 3:
            eid = _ensure_entity(graph, name, EntityType.PARTY, [])
            entity = graph.entities.get(eid)
            if entity and f"Shri {name}" not in entity.aliases:
                entity.aliases.append(f"Shri {name}")

    # Parties from affidavit deponent pattern: "I, Shri Name, aged about... do hereby solemnly affirm"
    deponent_pattern = re.compile(
        r'I,\s*(?:Shri|Smt|Ms|Mr|Mrs)\.?\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)',
    )
    for m in deponent_pattern.finditer(text[:500]):
        name = m.group(1).strip()
        if len(name) > 3:
            eid = _ensure_entity(graph, name, EntityType.PARTY, [])
            entity = graph.entities.get(eid)
            if entity and f"Shri {name}" not in entity.aliases:
                entity.aliases.append(f"Shri {name}")

    # Parties from "Name (Role)" pattern: "Sunni Central Waqf Board (Respondents)"
    paren_role_pattern = re.compile(
        r'([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*(?:\s+(?:Board|Trust|Akhara|Samiti|Sangh|Government|State|Committee|Federation|Society))?)\s*\((?:Plaintiff|Respondent|Petitioner|Defendant|Appellant)s?\)',
    )
    for m in paren_role_pattern.finditer(text[:3000]):
        name = m.group(1).strip()
        if len(name) > 3 and name.lower() not in _STOP_WORDS:
            _ensure_entity(graph, name, EntityType.PARTY, [])

    # Parties from affidavit "on behalf of X" pattern
    behalf_pattern = re.compile(
        r'(?:on behalf of|on behalf of the)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*(?:\s+(?:Board|Trust|Akhara|Samiti|Sangh|Committee|Federation|Society))?)',
    )
    for m in behalf_pattern.finditer(text[:1000]):
        name = m.group(1).strip()
        if len(name) > 3:
            _ensure_entity(graph, name, EntityType.PARTY, [])

    # Organization names as parties (common in large cases)
    org_patterns = [
        r'(Sunni Central (?:Board of )?Waqf(?: Board)?)',
        r'(Nirmohi Akhara)',
        r'(Ram Lalla(?: Virajman)?)',
        r'(Nirmohi\s*Akhara)',
    ]
    for pattern in org_patterns:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            name = m.group(1).strip()
            if len(name) > 3:
                _ensure_entity(graph, name, EntityType.PARTY, [])

    # Lawyers/Advocates — single-line patterns only
    lawyer_patterns = [
        r'(?:Advocate|Counsel|Sr\.?\s*Adv\.?|Adv\.?)\s+([A-Z][A-Za-z]+ [A-Z][A-Za-z]+)',
        r'(?:Learned\s+counsel)\s+for\s+(?:the\s+)?(?:Petitioner|Respondent|Plaintiff|Defendant):\s*Adv\.?\s*([A-Z][A-Za-z]+ [A-Z][A-Za-z]+)',
        r'(?:counsel\s+for\s+(?:the\s+)?(?:Petitioner|Respondent)):\s*Adv\.?\s*([A-Z][A-Za-z]+ [A-Z][A-Za-z]+)',
    ]
    for pattern in lawyer_patterns:
        for m in re.finditer(pattern, text):
            name = m.group(1).strip()
            if len(name) > 3:
                _ensure_entity(graph, name, EntityType.LAWYER, [])

    # Courts
    court_patterns = [
        r'(?:Hon\'ble\s+)?((?:Supreme Court|High Court|District Court|Sessions Court|Civil Court|Consumer Forum|National Consumer Disputes Redressal Commission|NCDRC|State Consumer Disputes Redressal Commission)(?:\s+at\s+[A-Z][A-Za-z]+)?)',
        r'(?:Hon\'ble\s+)?((?:Supreme|High|District|Sessions)\s+Court(?:\s+of\s+[A-Z][A-Za-z]+)?)',
    ]
    for pattern in court_patterns:
        for m in re.finditer(pattern, text):
            name = m.group(1).strip()
            _ensure_entity(graph, name, EntityType.COURT, [])

    # Legal sections — precise patterns
    section_patterns = [
        r'(Section\s+\d+[A-Za-z]*(?:\s+of\s+(?:the\s+)?(?:Registration Act|Evidence Act|Transfer of Property Act|Specific Relief Act|Contract Act|Companies Act|RERA|Consumer Protection Act|IPC|CrPC|CPC))?)',
        r'((?:Evidence Act|Registration Act|Transfer of Property Act|Specific Relief Act|Contract Act|Companies Act|RERA|Consumer Protection Act|IPC|CrPC|CPC)(?:\s*,?\s*Section\s+\d+)?)',
        r'(Section\s+\d+[A-Za-z]*\s+of\s+the\s+(?:Evidence|Registration)\s+Act)',
    ]
    for pattern in section_patterns:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            name = m.group(1).strip() if m.lastindex else m.group(0).strip()
            if len(name) > 3 and len(name) < 80:
                _ensure_entity(graph, name, EntityType.SECTION, [])


def _ensure_entity(graph: MemoryGraph, name: str, entity_type: EntityType, aliases: List[str]):
    """Add entity if not already present. Returns entity_id."""
    name_clean = name.strip()
    name_lower = name_clean.lower()

    # Check if entity already exists
    for eid, entity in graph.entities.items():
        if entity.canonical_name.lower() == name_lower:
            return eid
        if any(a.lower() == name_lower for a in entity.aliases):
            return eid

    # Fuzzy match: check if the new name is a significant token-level overlap with an existing entity
    # This catches cases like "SUNNI CENTRAL WAQF BOARD" vs "Sunni Central Board of Waqf"
    new_tokens = set(name_lower.split()) - {"of", "the", "and", "&", "for", "at", "in", "on"}
    if len(new_tokens) >= 2:
        for eid, entity in graph.entities.items():
            if entity.entity_type != entity_type:
                continue
            existing_tokens = set(entity.canonical_name.lower().split()) - {"of", "the", "and", "&", "for", "at", "in", "on"}
            overlap = new_tokens & existing_tokens
            # If >=60% of content tokens overlap, treat as same entity
            if len(overlap) >= max(2, int(0.6 * len(new_tokens))) and len(overlap) >= max(2, int(0.6 * len(existing_tokens))):
                # Merge: add new name as alias, keep the longer name as canonical
                if name_clean not in entity.aliases:
                    entity.aliases.append(name_clean)
                if len(name_clean) > len(entity.canonical_name):
                    entity.aliases.append(entity.canonical_name)
                    entity.canonical_name = name_clean
                return eid

    eid = new_id("ent")
    entity = Entity(
        entity_id=eid,
        entity_type=entity_type,
        canonical_name=name_clean,
        aliases=aliases + [name_clean],
    )
    graph.add_entity(entity)
    return eid


def _find_entity_in_text(text: str, graph: MemoryGraph, entity_type: EntityType = None) -> Optional[str]:
    """Find best matching entity in text."""
    text_lower = text.lower()
    best_match = None
    best_len = 0

    for eid, entity in graph.entities.items():
        if entity_type and entity.entity_type != entity_type:
            continue
        # Check canonical name
        if entity.canonical_name.lower() in text_lower and len(entity.canonical_name) > best_len:
            best_match = eid
            best_len = len(entity.canonical_name)
        # Check aliases
        for alias in entity.aliases:
            if alias.lower() in text_lower and len(alias) > best_len:
                best_match = eid
                best_len = len(alias)
    return best_match


def _resolve_deponent(text: str, graph: MemoryGraph) -> Optional[str]:
    """Resolve the deponent/filer of an affidavit document to a party entity."""
    # First check if affidavit is "on behalf of" an organization party
    behalf_match = re.search(
        r'(?:on behalf of|on behalf of the)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*(?:\s+(?:Board|Trust|Akhara|Samiti|Sangh|Committee|Federation|Society))?)',
        text[:1000], re.IGNORECASE
    )
    if behalf_match:
        org_name = behalf_match.group(1).strip()
        for eid, entity in graph.entities.items():
            if entity.entity_type == EntityType.PARTY:
                if org_name.lower() in entity.canonical_name.lower() or \
                   entity.canonical_name.lower() in org_name.lower():
                    return eid
                if any(org_name.lower() in a.lower() or a.lower() in org_name.lower() for a in entity.aliases):
                    return eid

    # "I, Shri Name, ... do hereby solemnly affirm"
    m = re.search(r'I,\s*(?:Shri|Smt|Ms|Mr|Mrs)\.?\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)', text)
    if m:
        name = m.group(1).strip()
        # Check if this person is a party
        for eid, entity in graph.entities.items():
            if entity.entity_type == EntityType.PARTY:
                if name.lower() in entity.canonical_name.lower() or \
                   any(name.lower() in a.lower() for a in entity.aliases):
                    return eid
        # If not found as party, find any entity matching
        for eid, entity in graph.entities.items():
            if name.lower() in entity.canonical_name.lower():
                return eid
    return None


def _resolve_doc_role(text: str, doc: LegalDocument, graph: MemoryGraph) -> dict:
    """Determine who made the claims in this document."""
    role = {"default_subject": None, "doc_type": doc.document_type}

    # For affidavits: the deponent (or their org) is the default subject
    if doc.document_type == "affidavit":
        role["default_subject"] = _resolve_deponent(text, graph)

    # For court orders/judgments: the court is the subject
    if doc.document_type in ("court_order", "judgment"):
        for eid, entity in graph.entities.items():
            if entity.entity_type == EntityType.COURT:
                role["default_subject"] = eid
                break
            if entity.entity_type == EntityType.JUDGE:
                role["default_subject"] = eid
                break

    return role


# ── Regex-based claim extraction ───────────────────────────────────────────────

def extract_regex_claims(text: str, doc: LegalDocument, graph: MemoryGraph) -> List[Claim]:
    """Extract claims using deterministic regex patterns."""
    claims = []
    source_id = doc.source_id
    timestamp = doc.filing_date or doc.timestamp

    # Determine document role for default subject resolution
    doc_role = _resolve_doc_role(text, doc, graph)

    def _resolve_subject(excerpt: str, hint_type: EntityType = None) -> Optional[str]:
        """Try to resolve subject from excerpt text, falling back to doc role."""
        # 1. Try to find party name directly in excerpt
        found = _find_entity_in_text(excerpt, graph, EntityType.PARTY if hint_type is None else hint_type)
        if found:
            return found

        # 2. For factual assertions, try "deponent states", "Petitioner submits", etc.
        role_match = re.search(
            r'(?:Petitioner|Respondent|Plaintiff|Defendant|Appellant|deponent|appellant)',
            excerpt, re.IGNORECASE
        )
        if role_match:
            role_word = role_match.group(0).lower()
            # Map role to known party entities by checking case header context
            for eid, entity in graph.entities.items():
                if entity.entity_type == EntityType.PARTY:
                    for alias in entity.aliases:
                        if role_word in alias.lower():
                            return eid

        # 3. For full document text search — find any party mentioned near the excerpt
        for eid, entity in graph.entities.items():
            if entity.entity_type == EntityType.PARTY:
                if entity.canonical_name.lower() in text[:500].lower():
                    # Only use as fallback if the excerpt mentions this party's role
                    pass

        # 4. Use document role fallback
        if doc_role["default_subject"]:
            return doc_role["default_subject"]

        return None

    def make_evidence_and_claim(claim_type: ClaimType, excerpt: str, predicate: str,
                                 subject_eid: Optional[str] = None,
                                 obj_val: Optional[str] = None,
                                 validity: ValidityStatus = ValidityStatus.CURRENT) -> Optional[Claim]:
        exc_clean = re.sub(r'\s+', ' ', excerpt).strip()[:200]
        cstart, cend = _char_span(text, exc_clean)
        conf = _confidence_heuristic(exc_clean, claim_type.value)
        if conf < 0.5:
            return None

        # Auto-resolve subject if not provided
        if not subject_eid:
            if claim_type in (ClaimType.COURT_ORDER, ClaimType.JUDICIAL_OBSERVATION):
                subject_eid = _resolve_subject(excerpt, EntityType.JUDGE)
            elif claim_type == ClaimType.LAWYER_PROMISE:
                subject_eid = _resolve_subject(excerpt, EntityType.LAWYER)
            else:
                subject_eid = _resolve_subject(excerpt)

        ev = EvidencePointer(
            evidence_id=new_id("ev"),
            source_id=source_id,
            source_type="legal_document",
            excerpt=exc_clean,
            char_start=cstart, char_end=cend,
            timestamp=timestamp,
            ingested_at=datetime.datetime.utcnow().isoformat() + "Z",
            confidence=conf,
            extractor_ver=EXTRACTOR_VER,
            schema_ver=SCHEMA_VER,
        )
        graph.add_evidence(ev)

        c = Claim(
            claim_id=new_id("clm"),
            claim_type=claim_type,
            subject_id=subject_eid or "unk",
            predicate=predicate[:100],
            object_id=None,
            object_value=(obj_val or excerpt)[:200],
            validity=validity,
            valid_from=timestamp,
            valid_until=None,
            evidence_ids=[ev.evidence_id],
            confidence=conf,
            tags=["legal", doc.document_type],
        )
        graph.add_claim(c)
        return c

    # Court Orders — subject is the court/judge
    for pattern in COURT_ORDER_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE):
            excerpt = m.group(0).strip()
            subject = _resolve_subject(excerpt, EntityType.JUDGE)
            c = make_evidence_and_claim(ClaimType.COURT_ORDER, excerpt,
                                         f"court_ordered: {excerpt[:60]}",
                                         subject_eid=subject)
            if c:
                claims.append(c)

    # Judicial Observations — subject is the judge
    for pattern in JUDICIAL_OBSERVATION_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE):
            excerpt = m.group(0).strip()
            subject = _resolve_subject(excerpt, EntityType.JUDGE)
            c = make_evidence_and_claim(ClaimType.JUDICIAL_OBSERVATION, excerpt,
                                         f"court_observed: {excerpt[:60]}",
                                         subject_eid=subject)
            if c:
                claims.append(c)

    # Date Claims
    for pattern in DATE_CLAIM_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE):
            excerpt = m.group(0).strip()
            c = make_evidence_and_claim(ClaimType.DATE_CLAIM, excerpt,
                                         f"date_claimed: {excerpt[:60]}")
            if c:
                claims.append(c)

    # Lawyer Promises
    for pattern in LAWYER_PROMISE_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE):
            excerpt = m.group(0).strip()
            lawyer_eid = _find_entity_in_text(excerpt, graph, EntityType.LAWYER)
            c = make_evidence_and_claim(ClaimType.LAWYER_PROMISE, excerpt,
                                         f"promised: {excerpt[:60]}",
                                         subject_eid=lawyer_eid)
            if c:
                claims.append(c)

    # Factual Assertions
    for pattern in FACTUAL_ASSERTION_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE):
            excerpt = m.group(0).strip()
            c = make_evidence_and_claim(ClaimType.FACTUAL_ASSERTION, excerpt,
                                         f"asserted: {excerpt[:60]}")
            if c:
                claims.append(c)

    # Evidence Submitted
    for pattern in EVIDENCE_SUBMITTED_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE):
            excerpt = m.group(0).strip()
            c = make_evidence_and_claim(ClaimType.EVIDENCE_SUBMITTED, excerpt,
                                         f"evidence_placed: {excerpt[:60]}")
            if c:
                claims.append(c)

    # Legal Arguments
    for pattern in LEGAL_ARGUMENT_PATTERNS:
        for m in re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE):
            excerpt = m.group(0).strip()
            c = make_evidence_and_claim(ClaimType.LEGAL_ARGUMENT, excerpt,
                                         f"argued: {excerpt[:60]}")
            if c:
                claims.append(c)

    return claims


# ── Claude-based claim extraction ──────────────────────────────────────────────

def extract_claude_claims(text: str, doc: LegalDocument, graph: MemoryGraph,
                          api_key: str = None) -> List[Claim]:
    """Extract claims using Claude API for high recall on messy legal text."""
    import anthropic

    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return []

    client = anthropic.Anthropic(api_key=api_key)

    # Process text in chunks of ~3000 chars to avoid token limits
    chunk_size = 3000
    claims = []
    source_id = doc.source_id
    timestamp = doc.filing_date or doc.timestamp

    for chunk_start in range(0, len(text), chunk_size):
        chunk = text[chunk_start:chunk_start + chunk_size]
        if len(chunk.strip()) < 50:
            continue

        prompt = f"""You are extracting structured legal claims from an Indian court document.
Extract ALL factual assertions, dates claimed, promises made, and positions argued.

For each extracted item return a JSON object with:
- claim_type: one of FACTUAL_ASSERTION|DATE_CLAIM|LEGAL_ARGUMENT|COURT_ORDER|JUDICIAL_OBSERVATION|LAWYER_PROMISE|EVIDENCE_SUBMITTED
- subject: who is making this claim
- predicate: what they are claiming in 10 words or less
- object: what/who the claim is about
- exact_quote: verbatim text from document, max 150 chars
- char_start: approximate character offset (integer)
- char_end: approximate character end offset (integer)
- confidence: 0.0 to 1.0

Return ONLY a JSON array. No preamble. No markdown fences.

Document text:
{chunk}"""

        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4096,
                messages=[{"role": "user", "content": prompt}],
            )
            result_text = response.content[0].text.strip()
            if result_text.startswith("```"):
                result_text = result_text.split("\n", 1)[1] if "\n" in result_text else result_text[3:]
            if result_text.endswith("```"):
                result_text = result_text[:-3]
            result_text = result_text.strip()

            extracted = json.loads(result_text)
            if not isinstance(extracted, list):
                extracted = [extracted]

            for item in extracted:
                claim_type_str = item.get("claim_type", "FACTUAL_ASSERTION")
                claim_type = _str_to_claim_type(claim_type_str)
                exact_quote = item.get("exact_quote", "")[:150]
                confidence = float(item.get("confidence", 0.7))
                if confidence < 0.5:
                    continue

                char_start = int(item.get("char_start", chunk_start)) + chunk_start
                char_end = int(item.get("char_end", char_start + len(exact_quote))) + chunk_start

                ev = EvidencePointer(
                    evidence_id=new_id("ev"),
                    source_id=source_id,
                    source_type="legal_document",
                    excerpt=exact_quote,
                    char_start=char_start,
                    char_end=char_end,
                    timestamp=timestamp,
                    ingested_at=datetime.datetime.utcnow().isoformat() + "Z",
                    confidence=confidence,
                    extractor_ver=EXTRACTOR_VER + "-claude",
                    schema_ver=SCHEMA_VER,
                )
                graph.add_evidence(ev)

                subject_name = item.get("subject", "")
                subject_eid = _find_entity_in_text(subject_name, graph) if subject_name else None

                predicate = item.get("predicate", "")[:100]
                obj_val = item.get("object", "")[:200]

                c = Claim(
                    claim_id=new_id("clm"),
                    claim_type=claim_type,
                    subject_id=subject_eid or "unk",
                    predicate=predicate,
                    object_id=None,
                    object_value=f"{obj_val} | {exact_quote}"[:200],
                    validity=ValidityStatus.CURRENT,
                    valid_from=timestamp,
                    valid_until=None,
                    evidence_ids=[ev.evidence_id],
                    confidence=confidence,
                    tags=["legal", "claude_extracted", doc.document_type],
                )
                graph.add_claim(c)
                claims.append(c)

        except Exception as e:
            print(f"  Claude extraction error (chunk {chunk_start}): {e}")
            continue

    return claims


# ── Legal-specific contradiction detection ─────────────────────────────────────

def detect_legal_contradictions(graph: MemoryGraph):
    """
    Legal-specific contradiction detection beyond the generic deduplicator:
    1. Two DATE_CLAIM claims about same event from same party with different dates → DISPUTED/HIGH
    2. Two FACTUAL_ASSERTION claims about same subject from same party that contradict → DISPUTED/HIGH
    3. A COURT_ORDER followed by a contradicting COURT_ORDER → REVERSAL chain
    """
    claims_list = list(graph.claims.values())
    date_claims = [c for c in claims_list if c.claim_type == ClaimType.DATE_CLAIM]
    factual_claims = [c for c in claims_list if c.claim_type == ClaimType.FACTUAL_ASSERTION]
    court_orders = [c for c in claims_list if c.claim_type == ClaimType.COURT_ORDER]

    disputes_found = 0

    # DATE_CLAIM contradictions — only flag when two claims about the SAME event
    # have different dates. NOT just any two date claims from the same party.
    for i, c1 in enumerate(date_claims):
        for c2 in date_claims[i + 1:]:
            if c1.subject_id == c2.subject_id and c1.subject_id != "unk":
                # Must be about the same specific event (strong overlap required)
                if _predicates_strong_overlap(c1.object_value, c2.object_value):
                    if _dates_differ(c1.object_value, c2.object_value):
                        _mark_disputed(graph, c1, c2, "DATE_CLAIM contradiction: same party, same event, different dates")
                        disputes_found += 1

    # FACTUAL_ASSERTION contradictions
    for i, c1 in enumerate(factual_claims):
        for c2 in factual_claims[i + 1:]:
            if c1.subject_id == c2.subject_id and c1.subject_id != "unk":
                if _predicates_overlap(c1.predicate, c2.predicate):
                    # Check if the object_values contain contradictory terms
                    if _values_contradict(c1.object_value, c2.object_value):
                        _mark_disputed(graph, c1, c2, "FACTUAL_ASSERTION contradiction: same party, contradictory facts")
                        disputes_found += 1

    # COURT_ORDER reversal chains
    for i, c1 in enumerate(court_orders):
        for c2 in court_orders[i + 1:]:
            if _predicates_overlap(c1.predicate, c2.predicate):
                # c2 is later than c1 and contradicts it
                if (c1.valid_from and c2.valid_from and c1.valid_from < c2.valid_from):
                    c1.validity = ValidityStatus.HISTORICAL
                    c1.valid_until = c2.valid_from
                    c1.superseded_by = c2.claim_id
                    c2.supersedes = c1.claim_id

                    rel = Relation(
                        relation_id=new_id("rel"),
                        relation_type=RelationType.SUPERSEDES,
                        from_id=c2.claim_id,
                        to_id=c1.claim_id,
                        evidence_ids=c1.evidence_ids + c2.evidence_ids,
                        attributes={"reason": "COURT_ORDER reversal"},
                    )
                    graph.add_relation(rel)
                    disputes_found += 1

    print(f"  Legal contradictions detected: {disputes_found}")


# ── Cross-party contradiction detection ────────────────────────────────────────

# Topic keyword groups for matching related claims across parties
TOPIC_GROUPS = {
    "ownership": ["property", "purchased", "purchase", "bought", "buy", "sale", "sold",
                  "owner", "ownership", "title", "deed", "registered", "registration",
                  "acquired", "acquire"],
    "tenancy":   ["tenant", "tenancy", "rent", "rented", "licensee", "licence",
                  "occupation", "inducted", "rent agreement", "lease"],
    "payment":   ["paid", "payment", "consideration", "amount", "rs.", "rupees",
                  "bank transfer", "money", "received", "deposit", "transaction",
                  "crore", "lakh", "compensation"],
    "possession":["possession", "occupied", "occupying", "physical possession",
                  "in possession", "handover", "vacated", "attachment"],
    "forgery":   ["forged", "forgery", "fabricated", "fake", "fabrication",
                  "false", "fabricated document", "forged document", "bogus"],
    "evidence":  ["exhibit", "annexure", "evidence", "document", "record",
                  "filed", "placed on record", "submitted", "archaeological"],
    "religious_site": ["temple", "mosque", "masjid", "birthplace", "site", "chabutra",
                       "worship", "pooja", "namaz", "prayer", "shrine", "waqf",
                       "janmabhoomi", "ayodhya", "idol", "deity"],
    "existence": ["existed", "existence", "constructed", "built", "demolished",
                  "pre-existing", "beneath", "structure", "foundation"],
    "use_status": ["functioning", "in use", "abandoned", "continuous use",
                   "offered prayers", "no namaz", "not functioning"],
}

CROSS_PARTY_OPPOSITES = [
    (["purchased", "bought", "acquired", "sale deed", "registered sale", "owner"],
     ["tenant", "tenancy", "rented", "licensee", "never purchased", "never bought"]),
    (["paid", "payment", "consideration", "received payment", "bank transfer"],
     ["never received", "not paid", "no payment", "never paid", "unpaid"]),
    (["sale deed", "executed", "signed", "genuine"],
     ["forged", "fabricated", "fake", "forgery", "fabricated document", "never executed"]),
    (["sold", "transferred", "conveyed"],
     ["not sold", "never sold", "did not sell"]),
    (["possessed", "in possession", "took possession", "physical possession"],
     ["unlawful occupation", "illegally occupied", "trespasser"]),
    (["temple", "hindu structure", "pre-existing temple", "ram temple", "birthplace of lord", "janmabhoomi"],
     ["no temple", "not a temple", "vacant land", "no pre-existing", "without basis", "without any", "no archaeological"]),
    (["functioning", "continuous use", "offered namaz", "offering namaz", "prayer", "in use", "place of worship"],
     ["not functioning", "abandoned", "no namaz", "not a functioning", "effectively abandoned", "no regular namaz"]),
    (["miraculous", "appeared", "restoration", "rightful", "divine"],
     ["planned", "intrusion", "trespass", "illegal", "unauthorized", "planned act"]),
    (["functioning mosque", "mosque was", "offering namaz", "continuously from", "place of worship for"],
     ["not a functioning", "no namaz", "no regular namaz", "not functioning"]),
    (["recognized as", "revenue records", "classified as", "hindu religious"],
     ["never been recognized", "without basis", "without any archaeological"]),
]


def detect_cross_party_contradictions(graph: MemoryGraph):
    """
    THE KEY DETECTION: Find opposing claims from DIFFERENT parties.
    This is what makes VAKIL useful — Petitioner says X, Respondent says opposite.
    """
    claims_list = [c for c in graph.claims.values()
                   if c.subject_id != "unk" and c.validity in (ValidityStatus.CURRENT, ValidityStatus.DISPUTED)]

    # Group claims by party
    party_claims: Dict[str, List[Claim]] = {}
    for c in claims_list:
        entity = graph.entities.get(c.subject_id)
        if entity and entity.entity_type == EntityType.PARTY:
            party_claims.setdefault(c.subject_id, []).append(c)

    if len(party_claims) < 2:
        return  # Need at least 2 parties for cross-party contradictions

    cross_party_disputes = 0

    for party_a_id in party_claims:
        for party_b_id in party_claims:
            if party_a_id >= party_b_id:
                continue  # avoid duplicate pairs

            claims_a = party_claims[party_a_id]
            claims_b = party_claims[party_b_id]

            for c_a in claims_a:
                for c_b in claims_b:
                    reason = _check_cross_party_conflict(graph, c_a, c_b)
                    if reason:
                        party_a_name = _entity_name(graph, party_a_id)
                        party_b_name = _entity_name(graph, party_b_id)

                        c_a.validity = ValidityStatus.DISPUTED
                        c_b.validity = ValidityStatus.DISPUTED

                        ev_a = _get_evidence_text(graph, c_a)
                        ev_b = _get_evidence_text(graph, c_b)

                        courtroom = (
                            f"{party_a_name}'s statement on {c_a.valid_from or 'unknown date'}: "
                            f"\"{ev_a[:120]}\" [Source: {c_a.evidence_ids[0] if c_a.evidence_ids else 'unknown'}]. "
                            f"However, {party_b_name}'s statement on {c_b.valid_from or 'unknown date'}: "
                            f"\"{ev_b[:120]}\" [Source: {c_b.evidence_ids[0] if c_b.evidence_ids else 'unknown'}]."
                        )

                        rel = Relation(
                            relation_id=new_id("rel"),
                            relation_type=RelationType.CONTRADICTS,
                            from_id=c_a.claim_id,
                            to_id=c_b.claim_id,
                            evidence_ids=c_a.evidence_ids + c_b.evidence_ids,
                            attributes={
                                "severity": "HIGH",
                                "reason": f"CROSS-PARTY: {party_a_name} vs {party_b_name} — {reason}",
                                "party_a": party_a_name,
                                "party_b": party_b_name,
                                "courtroom_text": courtroom,
                            },
                        )
                        graph.add_relation(rel)
                        cross_party_disputes += 1

    print(f"  Cross-party contradictions detected: {cross_party_disputes}")


def _check_cross_party_conflict(graph: MemoryGraph, c1: Claim, c2: Claim) -> Optional[str]:
    """Check if two claims from different parties logically conflict."""
    v1 = (c1.object_value or "").lower()
    v2 = (c2.object_value or "").lower()
    combined = v1 + " " + v2

    # Check opposite keyword pairs
    for group_a_words, group_b_words in CROSS_PARTY_OPPOSITES:
        a_in_1 = any(w in v1 for w in group_a_words)
        b_in_2 = any(w in v2 for w in group_b_words)
        a_in_2 = any(w in v2 for w in group_a_words)
        b_in_1 = any(w in v1 for w in group_b_words)

        if (a_in_1 and b_in_2) or (a_in_2 and b_in_1):
            # Must share a topic (property, possession, etc.)
            shared_topic = False
            for topic, keywords in TOPIC_GROUPS.items():
                if any(k in combined for k in keywords):
                    if _claim_mentions_topic(c1, keywords) or _claim_mentions_topic(c2, keywords):
                        shared_topic = True
                        break
            if shared_topic:
                return f"opposing claims detected"

    # Check same-topic, opposite stance (both assert ownership/tenancy)
    c1_topics = set()
    c2_topics = set()
    for topic, keywords in TOPIC_GROUPS.items():
        if _claim_mentions_topic(c1, keywords):
            c1_topics.add(topic)
        if _claim_mentions_topic(c2, keywords):
            c2_topics.add(topic)

    overlap = c1_topics & c2_topics
    if overlap and c1.claim_type in (ClaimType.FACTUAL_ASSERTION, ClaimType.DATE_CLAIM) \
              and c2.claim_type in (ClaimType.FACTUAL_ASSERTION, ClaimType.DATE_CLAIM):
        # Same topic, different parties, both making assertions = potential conflict
        if v1 and v2 and v1 != v2:
            # Check if they're truly opposing (not just different details)
            if _values_contradict(v1, v2):
                return f"contradictory assertions about {', '.join(overlap)}"

    # Cross-party same-topic FACTUAL_ASSERTION: different parties asserting about the same
    # topic (e.g., one says "temple existed", other says "no temple existed")
    if overlap and c1.claim_type in (ClaimType.FACTUAL_ASSERTION, ClaimType.DATE_CLAIM) \
              and c2.claim_type in (ClaimType.FACTUAL_ASSERTION, ClaimType.DATE_CLAIM):
        # Check for negation/contradiction patterns
        for topic_name in overlap:
            topic_keywords = TOPIC_GROUPS.get(topic_name, [])
            # Both mention the topic but in opposing ways
            negation_words = ["not", "no ", "never", "without", "denied", "false", "fabricated",
                            "baseless", "unfounded", "incorrect", "untrue"]
            has_neg1 = any(n in v1 for n in negation_words)
            has_neg2 = any(n in v2 for n in negation_words)
            if has_neg1 != has_neg2:  # Exactly one has a negation
                # Both mention topic keywords
                if _claim_mentions_topic(c1, topic_keywords) and _claim_mentions_topic(c2, topic_keywords):
                    return f"contradictory claims about {topic_name}"

    return None


def _claim_mentions_topic(claim: Claim, keywords: List[str]) -> bool:
    text = ((claim.object_value or "") + " " + (claim.predicate or "")).lower()
    return any(kw in text for kw in keywords)


def _entity_name(graph: MemoryGraph, eid: str) -> str:
    entity = graph.entities.get(eid)
    return entity.canonical_name if entity else eid


def _get_evidence_text(graph: MemoryGraph, claim: Claim) -> str:
    for evid in claim.evidence_ids[:1]:
        ev = graph.evidence.get(evid)
        if ev:
            return ev.excerpt
    return claim.object_value or ""


# ── Master extraction pipeline ─────────────────────────────────────────────────

def run_legal_extraction(documents: List[LegalDocument], graph: MemoryGraph,
                         use_claude: bool = True) -> dict:
    """
    Run full legal extraction pipeline over all loaded documents.
    Two-pass: entities first across ALL docs, then claims.
    """
    stats = {"documents": 0, "regex_claims": 0, "claude_claims": 0,
             "entities": 0, "contradictions": 0}

    # PASS 1: Extract all entities from ALL documents first
    doc_texts = {}
    for doc in documents:
        stats["documents"] += 1
        graph.add_artifact(doc)
        full_text = "\n".join(p.get("text", "") for p in doc.pages)
        doc_texts[doc.artifact_id] = full_text
        extract_legal_entities(full_text, doc, graph)

    stats["entities"] = len(graph.entities)

    # PASS 2: Extract claims now that all entities are available
    for doc in documents:
        full_text = doc_texts[doc.artifact_id]

        # Regex extraction
        regex_claims = extract_regex_claims(full_text, doc, graph)
        stats["regex_claims"] += len(regex_claims)

        # Claude extraction (if enabled)
        if use_claude:
            claude_claims = extract_claude_claims(full_text, doc, graph)
            stats["claude_claims"] += len(claude_claims)

        # Add FILED_BY relations for entities found in document
        for eid, entity in graph.entities.items():
            if entity.entity_type == EntityType.PARTY:
                name_lower = entity.canonical_name.lower()
                if name_lower in full_text.lower():
                    rel = Relation(
                        relation_id=new_id("rel"),
                        relation_type=RelationType.FILED_BY,
                        from_id=doc.artifact_id,
                        to_id=eid,
                        evidence_ids=[],
                        valid_from=doc.filing_date or doc.timestamp,
                    )
                    graph.add_relation(rel)

    stats["entities"] = len(graph.entities)

    # Run legal contradiction detection
    detect_legal_contradictions(graph)
    detect_cross_party_contradictions(graph)
    stats["contradictions"] = sum(
        1 for c in graph.claims.values() if c.validity == ValidityStatus.DISPUTED
    )

    print(f"Legal extraction complete: {stats}")
    return stats


# ── Internal helpers ───────────────────────────────────────────────────────────

def _char_span(text: str, excerpt: str) -> Tuple[int, int]:
    idx = text.find(excerpt[:40])
    if idx == -1:
        return 0, min(len(excerpt), len(text))
    return idx, idx + len(excerpt)


def _confidence_heuristic(excerpt: str, claim_type: str) -> float:
    base = 0.65
    if len(excerpt) > 50: base += 0.1
    if len(excerpt) > 100: base += 0.05
    # Certain types are more reliable when regex-matched
    if claim_type in ("COURT_ORDER", "JUDICIAL_OBSERVATION"):
        base += 0.1
    return min(base, 0.95)


def _str_to_claim_type(s: str) -> ClaimType:
    mapping = {
        "COURT_ORDER": ClaimType.COURT_ORDER,
        "JUDICIAL_OBSERVATION": ClaimType.JUDICIAL_OBSERVATION,
        "LEGAL_ARGUMENT": ClaimType.LEGAL_ARGUMENT,
        "FACTUAL_ASSERTION": ClaimType.FACTUAL_ASSERTION,
        "LAWYER_PROMISE": ClaimType.LAWYER_PROMISE,
        "EVIDENCE_SUBMITTED": ClaimType.EVIDENCE_SUBMITTED,
        "DATE_CLAIM": ClaimType.DATE_CLAIM,
    }
    return mapping.get(s, ClaimType.FACT)


def _predicates_overlap(pred1: str, pred2: str) -> bool:
    """Check if two predicates refer to the same topic."""
    p1_tokens = set(re.findall(r'[a-z]+', pred1.lower()))
    p2_tokens = set(re.findall(r'[a-z]+', pred2.lower()))
    if not p1_tokens or not p2_tokens:
        return False
    overlap = p1_tokens & p2_tokens
    return len(overlap) >= min(2, min(len(p1_tokens), len(p2_tokens)))


def _predicates_strong_overlap(v1: str, v2: str) -> bool:
    """Strong overlap check — requires 3+ shared content words for DATE_CLAIM contradiction."""
    stop = {"the", "a", "an", "is", "was", "in", "on", "at", "to", "of", "and",
            "that", "this", "by", "for", "with", "from", "as", "it", "has", "had",
            "been", "not", "said", "dated", "on", "same", "alleged", "also"}
    t1 = set(re.findall(r'[a-z]+', v1.lower())) - stop
    t2 = set(re.findall(r'[a-z]+', v2.lower())) - stop
    if not t1 or not t2:
        return False
    overlap = t1 & t2
    return len(overlap) >= 3


def _dates_differ(v1: str, v2: str) -> bool:
    """Check if two values contain different actual dates."""
    date_pattern = re.compile(r'(\d{1,2})\s*(?:st|nd|rd|th)?\s*(?:January|February|March|April|May|June|July|August|September|October|November|December)\s*(\d{4})', re.IGNORECASE)
    short_date = re.compile(r'(\d{1,2}[./-]\d{1,2}[./-]\d{2,4})')
    dates1 = set(m.group(0).lower() for m in date_pattern.finditer(v1))
    dates2 = set(m.group(0).lower() for m in date_pattern.finditer(v2))
    dates1.update(m.group(0) for m in short_date.finditer(v1))
    dates2.update(m.group(0) for m in short_date.finditer(v2))
    if not dates1 or not dates2:
        return False
    # If they have different dates AND share event keywords
    return dates1 != dates2


def _values_contradict(v1: str, v2: str) -> bool:
    """Heuristic check for contradictory values."""
    contradiction_pairs = [
        ("present", "absent"), ("true", "false"), ("yes", "no"),
        ("paid", "unpaid"), ("owned", "not owned"), ("sold", "not sold"),
        ("agreed", "denied"), ("granted", "rejected"), ("exists", "does not exist"),
    ]
    v1_lower, v2_lower = v1.lower(), v2.lower()
    for a, b in contradiction_pairs:
        if (a in v1_lower and b in v2_lower) or (b in v1_lower and a in v2_lower):
            return True
    return False


def _mark_disputed(graph: MemoryGraph, c1: Claim, c2: Claim, reason: str):
    """Mark two claims as DISPUTED and add a CONTRADICTS relation."""
    c1.validity = ValidityStatus.DISPUTED
    c2.validity = ValidityStatus.DISPUTED
    c1.tags = list(set(c1.tags + ["disputed", "severity:HIGH"]))
    c2.tags = list(set(c2.tags + ["disputed", "severity:HIGH"]))

    rel = Relation(
        relation_id=new_id("rel"),
        relation_type=RelationType.CONTRADICTS,
        from_id=c1.claim_id,
        to_id=c2.claim_id,
        evidence_ids=c1.evidence_ids + c2.evidence_ids,
        attributes={"reason": reason, "severity": "HIGH"},
    )
    graph.add_relation(rel)
