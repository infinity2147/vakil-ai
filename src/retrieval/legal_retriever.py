"""
VAKIL AI — Legal Retrieval Engine
===================================
Specialized query methods for legal case analysis.
Extends the Layer10 RetrievalEngine — does not modify it.

Query types:
  - query_contradictions()   — all DISPUTED claims, filterable by party
  - query_timeline()         — chronological events with gaps flagged
  - query_unresolved_promises() — LAWYER_PROMISE without matching EVIDENCE_SUBMITTED
  - query_judicial_observations() — all JUDICIAL_OBSERVATION claims grouped by topic
"""

import re, json, datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from schema import (
    MemoryGraph, Claim, EvidencePointer, Entity,
    ClaimType, ValidityStatus, RelationType
)
from retriever import ContextPack

DISCLAIMER = (
    "VAKIL AI surfaces information from your documents. "
    "It does not provide legal advice. Consult a qualified advocate for legal decisions."
)


class LegalRetrievalEngine:
    """Legal-specific retrieval built on top of the MemoryGraph."""

    def __init__(self, graph: MemoryGraph):
        self.graph = graph
        self._build_artifact_index()

    def _build_artifact_index(self):
        """Build lookup indexes for fast retrieval."""
        self.artifact_by_id: Dict[str, dict] = {}
        for aid, art in self.graph.artifacts.items():
            self.artifact_by_id[aid] = art.to_dict()

        self.entity_by_id: Dict[str, Entity] = dict(self.graph.entities)
        self.claims_by_type: Dict[ClaimType, List[Claim]] = defaultdict(list)
        for c in self.graph.claims.values():
            self.claims_by_type[c.claim_type].append(c)

    # ── Contradiction query ────────────────────────────────────────────────────

    def query_contradictions(self, entity_name: Optional[str] = None) -> List[dict]:
        """
        Return all DISPUTED claims in the case.
        If entity_name provided, filter to contradictions involving that party.
        """
        entity_filter = None
        if entity_name:
            entity_filter = self._resolve_entity(entity_name)

        contradictions = []

        # Find all CONTRADICTS relations
        for rel in self.graph.relations.values():
            if rel.relation_type != RelationType.CONTRADICTS:
                continue

            c1 = self.graph.claims.get(rel.from_id)
            c2 = self.graph.claims.get(rel.to_id)
            if not c1 or not c2:
                continue

            # Apply entity filter
            if entity_filter:
                if c1.subject_id != entity_filter and c2.subject_id != entity_filter:
                    continue

            ev1 = self._get_evidence_for_claim(c1)
            ev2 = self._get_evidence_for_claim(c2)

            party1 = self._entity_name(c1.subject_id)
            party2 = self._entity_name(c2.subject_id)

            contradictions.append({
                "claim_a": {
                    "claim_id": c1.claim_id,
                    "claim_type": c1.claim_type.value,
                    "party": party1,
                    "predicate": c1.predicate,
                    "object_value": c1.object_value or "",
                    "valid_from": c1.valid_from or "",
                    "evidence": ev1,
                },
                "claim_b": {
                    "claim_id": c2.claim_id,
                    "claim_type": c2.claim_type.value,
                    "party": party2,
                    "predicate": c2.predicate,
                    "object_value": c2.object_value or "",
                    "valid_from": c2.valid_from or "",
                    "evidence": ev2,
                },
                "severity": rel.attributes.get("severity", "MEDIUM"),
                "reason": rel.attributes.get("reason", "Contradicting claims"),
                "courtroom_text": self._format_contradiction_text(
                    party1, c1.object_value, ev1,
                    party2 if party2 != party1 else party1, c2.object_value, ev2
                ),
            })

        # Also check SUPERSEDES relations
        for rel in self.graph.relations.values():
            if rel.relation_type != RelationType.SUPERSEDES:
                continue

            c_new = self.graph.claims.get(rel.from_id)
            c_old = self.graph.claims.get(rel.to_id)
            if not c_new or not c_old:
                continue

            if entity_filter and c_new.subject_id != entity_filter and c_old.subject_id != entity_filter:
                continue

            ev_new = self._get_evidence_for_claim(c_new)
            ev_old = self._get_evidence_for_claim(c_old)

            contradictions.append({
                "claim_a": {
                    "claim_id": c_old.claim_id,
                    "claim_type": c_old.claim_type.value,
                    "party": self._entity_name(c_old.subject_id),
                    "predicate": c_old.predicate,
                    "object_value": c_old.object_value or "",
                    "valid_from": c_old.valid_from or "",
                    "evidence": ev_old,
                },
                "claim_b": {
                    "claim_id": c_new.claim_id,
                    "claim_type": c_new.claim_type.value,
                    "party": self._entity_name(c_new.subject_id),
                    "predicate": c_new.predicate,
                    "object_value": c_new.object_value or "",
                    "valid_from": c_new.valid_from or "",
                    "evidence": ev_new,
                },
                "severity": "HIGH",
                "reason": rel.attributes.get("reason", "Order superseded"),
                "courtroom_text": (
                    f"Court order dated {c_old.valid_from or 'unknown'} was superseded by "
                    f"order dated {c_new.valid_from or 'unknown'}. "
                    f"Earlier: {c_old.object_value[:100]} → Later: {c_new.object_value[:100]}"
                ),
            })

        return contradictions

    # ── Timeline query ─────────────────────────────────────────────────────────

    def query_timeline(self) -> List[dict]:
        """
        Return every event in chronological order, grouped by type.
        Flags gaps — periods with no activity.
        """
        events = []

        for c in self.graph.claims.values():
            ev_data = self._get_evidence_for_claim(c)
            source_info = ev_data[0] if ev_data else {}

            event_type = self._classify_timeline_event(c.claim_type)

            events.append({
                "date": c.valid_from or "unknown",
                "event_type": event_type,
                "description": f"{self._entity_name(c.subject_id)}: {c.predicate}",
                "details": c.object_value or "",
                "claim_type": c.claim_type.value,
                "validity": c.validity.value,
                "source": {
                    "document": source_info.get("source_id", ""),
                    "excerpt": source_info.get("excerpt", "")[:150],
                    "char_start": source_info.get("char_start", 0),
                    "char_end": source_info.get("char_end", 0),
                },
            })

        # Sort by date
        events.sort(key=lambda e: e["date"] if e["date"] != "unknown" else "0000")

        # Detect gaps
        prev_date = None
        for event in events:
            if event["date"] != "unknown":
                if prev_date:
                    try:
                        d1 = datetime.datetime.fromisoformat(event["date"].replace("Z", ""))
                        d0 = datetime.datetime.fromisoformat(prev_date.replace("Z", ""))
                        gap_days = (d1 - d0).days
                        if gap_days > 90:
                            event["gap_from_previous"] = f"{gap_days} days gap"
                            event["is_gap"] = True
                    except (ValueError, TypeError):
                        pass
                prev_date = event["date"]

        return events

    # ── Unresolved promises query ──────────────────────────────────────────────

    def query_unresolved_promises(self) -> List[dict]:
        """
        Return all LAWYER_PROMISE claims where no corresponding EVIDENCE_SUBMITTED
        claim exists for the same subject matter.
        """
        promises = self.claims_by_type.get(ClaimType.LAWYER_PROMISE, [])
        evidence_claims = self.claims_by_type.get(ClaimType.EVIDENCE_SUBMITTED, [])

        unresolved = []
        for promise in promises:
            # Check if any EVIDENCE_SUBMITTED claim covers the same topic
            resolved = False
            for ec in evidence_claims:
                if self._predicates_overlap(promise.predicate, ec.predicate):
                    resolved = True
                    break
                if promise.subject_id == ec.subject_id and ec.subject_id != "unk":
                    if self._topics_overlap(promise.object_value, ec.object_value):
                        resolved = True
                        break

            if not resolved:
                ev_data = self._get_evidence_for_claim(promise)
                source_info = ev_data[0] if ev_data else {}

                # Count hearings since promise
                hearings_since = self._count_hearings_since(promise.valid_from)

                unresolved.append({
                    "who": self._entity_name(promise.subject_id),
                    "what": promise.object_value or promise.predicate,
                    "when": promise.valid_from or "unknown",
                    "hearings_ago": hearings_since,
                    "source": {
                        "document": source_info.get("source_id", ""),
                        "excerpt": source_info.get("excerpt", "")[:150],
                    },
                    "claim_id": promise.claim_id,
                })

        # Sort by most overdue first
        unresolved.sort(key=lambda x: x["hearings_ago"], reverse=True)
        return unresolved

    # ── Judicial observations query ────────────────────────────────────────────

    def query_judicial_observations(self) -> List[dict]:
        """
        Return all JUDICIAL_OBSERVATION claims, grouped by topic/entity,
        sorted by recency.
        """
        observations = self.claims_by_type.get(ClaimType.JUDICIAL_OBSERVATION, [])

        result = []
        for obs in observations:
            ev_data = self._get_evidence_for_claim(obs)
            source_info = ev_data[0] if ev_data else {}

            # Extract topic from the observation
            topic = self._extract_topic(obs.predicate + " " + (obs.object_value or ""))

            result.append({
                "observation": obs.object_value or obs.predicate,
                "date": obs.valid_from or "unknown",
                "topic": topic,
                "related_entity": self._entity_name(obs.subject_id),
                "source": {
                    "document": source_info.get("source_id", ""),
                    "excerpt": source_info.get("excerpt", "")[:200],
                    "char_start": source_info.get("char_start", 0),
                    "char_end": source_info.get("char_end", 0),
                },
                "claim_id": obs.claim_id,
            })

        # Sort by recency
        result.sort(key=lambda x: x["date"] if x["date"] != "unknown" else "0000", reverse=True)

        # Group by topic
        grouped = defaultdict(list)
        for obs in result:
            grouped[obs["topic"]].append(obs)

        return {"observations": result, "grouped_by_topic": dict(grouped)}

    # ── Free-text query (delegates to base engine or simple search) ────────────

    def query_free_text(self, question: str) -> dict:
        """Natural language answers grounded in case documents.

        Strategy:
        1. Try base TF-IDF retriever
        2. If nothing found, return most recent high-priority claims
           (court orders, observations, factual assertions) sorted by date
        3. Always returns something useful — never empty
        """
        from retrieval.retriever import RetrievalEngine

        base_engine = RetrievalEngine(self.graph)
        pack = base_engine.retrieve(question)

        # If base retriever found nothing useful, return the most recent
        # important claims so the user always gets context
        if not pack.ranked_claims:
            pack = self._fallback_recent_claims(question)

        nl_answer = self._generate_answer(question, pack)

        return {
            "question": question,
            "answer": nl_answer,
            "answer_hint": pack.answer_hint,
            "claims": pack.ranked_claims,
            "evidence": pack.evidence_snippets,
            "conflicts": pack.conflicts,
            "disclaimer": DISCLAIMER,
        }

    def _fallback_recent_claims(self, question: str):
        """When TF-IDF fails, return the most recent high-priority claims."""
        pack = ContextPack.__new__(ContextPack)
        pack.question = question
        pack.matched_entities = []
        pack.ranked_claims = []
        pack.evidence_snippets = []
        pack.conflicts = []
        pack.answer_hint = ""

        # Priority order: court orders and observations first, then factual assertions
        type_priority = {
            ClaimType.COURT_ORDER: 10,
            ClaimType.JUDICIAL_OBSERVATION: 9,
            ClaimType.FACTUAL_ASSERTION: 7,
            ClaimType.LEGAL_ARGUMENT: 6,
            ClaimType.LAWYER_PROMISE: 5,
            ClaimType.EVIDENCE_SUBMITTED: 4,
            ClaimType.DATE_CLAIM: 3,
            ClaimType.DECISION: 8,
            ClaimType.REVERSAL: 8,
        }

        # Score each claim by type priority + recency
        scored = []
        for c in self.graph.claims.values():
            priority = type_priority.get(c.claim_type, 1)
            # Recency: more recent = higher score
            recency = 0
            if c.valid_from:
                try:
                    d = datetime.datetime.fromisoformat(c.valid_from.replace("Z", ""))
                    recency = d.timestamp()
                except (ValueError, TypeError):
                    recency = 0
            # Disputed claims get a bump
            disputed_boost = 2 if c.validity == ValidityStatus.DISPUTED else 0
            scored.append((priority + disputed_boost, recency, c))

        # Sort by priority desc, then recency desc
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)

        seen_ev = set()
        for _, _, c in scored[:8]:
            entity = self.graph.entities.get(c.subject_id)
            pack.ranked_claims.append({
                "claim_id": c.claim_id,
                "claim_type": c.claim_type.value,
                "subject": entity.canonical_name if entity else c.subject_id,
                "predicate": c.predicate,
                "object": c.object_value or "",
                "validity": c.validity.value,
                "valid_from": c.valid_from,
                "confidence": round(c.confidence, 3),
            })
            for eid in c.evidence_ids[:2]:
                if eid not in seen_ev:
                    seen_ev.add(eid)
                    ev = self.graph.evidence.get(eid)
                    if ev:
                        pack.evidence_snippets.append({
                            "evidence_id": eid,
                            "source_id": ev.source_id,
                            "excerpt": ev.excerpt[:200],
                            "char_start": ev.char_start,
                            "confidence": round(ev.confidence, 3),
                        })

        # Surface any disputes
        disputed = [c for c in self.graph.claims.values() if c.validity == ValidityStatus.DISPUTED]
        if disputed:
            pack.conflicts.append({
                "type": "disputed_claims",
                "count": len(disputed),
                "note": f"{len(disputed)} claims in this case have conflicting evidence",
            })

        return pack

    def _generate_answer(self, question: str, pack) -> str:
        """Generate a human-readable answer from retrieved claims."""
        if not pack.ranked_claims:
            return "No relevant information found in the case documents for this question."

        parts = []
        seen_parties = set()

        for i, claim in enumerate(pack.ranked_claims[:5]):
            subject = claim.get("subject", "Unknown")
            predicate = claim.get("predicate", "")
            obj = claim.get("object", "")
            validity = claim.get("validity", "CURRENT")
            claim_type = claim.get("claim_type", "FACT")
            date = claim.get("valid_from", "")

            source_ref = ""
            ev_snippets = pack.evidence_snippets
            if i < len(ev_snippets):
                src = ev_snippets[i].get("source_id", "")
                if src:
                    source_ref = f" [Source: {src}]"

            if claim_type == "COURT_ORDER":
                sentence = f"The court {self._extract_order_action(obj)}{source_ref}."
            elif claim_type == "JUDICIAL_OBSERVATION":
                sentence = f"The court observed that {obj[:150]}{source_ref}."
            elif claim_type == "FACTUAL_ASSERTION":
                sentence = f"{subject} stated that {obj[:150]}{source_ref}."
            elif claim_type == "DATE_CLAIM":
                sentence = f"According to {subject}, {obj[:150]}{source_ref}."
            elif claim_type == "LAWYER_PROMISE":
                sentence = f"Counsel for {subject} undertook to {obj[:120]}{source_ref}."
            elif claim_type == "EVIDENCE_SUBMITTED":
                sentence = f"{subject} placed on record: {obj[:120]}{source_ref}."
            else:
                sentence = f"{subject} {predicate}: {obj[:120]}{source_ref}."

            if validity == "DISPUTED":
                sentence += " (DISPUTED — see Contradictions tab)"

            parts.append(sentence)
            seen_parties.add(subject)

        # Add contradiction context if conflicts exist
        if pack.conflicts:
            parts.append(f"\nNote: {len(pack.conflicts)} conflicting claim(s) exist related to this question.")

        answer = " ".join(parts)

        if len(answer) > 800:
            answer = answer[:797] + "..."

        return answer

    def _extract_order_action(self, text: str) -> str:
        """Extract what the court ordered from the text."""
        text_lower = text.lower()
        if "directed" in text_lower:
            return f"directed that {text[:120]}"
        if "ordered" in text_lower:
            return f"ordered that {text[:120]}"
        if "adjourned" in text_lower:
            return f"adjourned the matter — {text[:100]}"
        return text[:130]

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _resolve_entity(self, name: str) -> Optional[str]:
        """Resolve entity name to entity_id."""
        name_lower = name.lower()
        for eid, entity in self.graph.entities.items():
            if entity.canonical_name.lower() == name_lower:
                return eid
            for alias in entity.aliases:
                if alias.lower() == name_lower:
                    return eid
        return None

    def _entity_name(self, eid: str) -> str:
        entity = self.graph.entities.get(eid)
        return entity.canonical_name if entity else eid

    def _get_evidence_for_claim(self, claim: Claim) -> List[dict]:
        results = []
        for evid in claim.evidence_ids[:3]:
            ev = self.graph.evidence.get(evid)
            if ev:
                results.append({
                    "evidence_id": ev.evidence_id,
                    "source_id": ev.source_id,
                    "excerpt": ev.excerpt[:200],
                    "char_start": ev.char_start,
                    "char_end": ev.char_end,
                    "timestamp": ev.timestamp,
                    "confidence": round(ev.confidence, 3),
                })
        return results

    def _format_contradiction_text(self, party_a: str, claim_a: str, ev_a: list,
                                    party_b: str, claim_b: str, ev_b: list) -> str:
        """Generate ready-to-use courtroom argument text."""
        src_a = ev_a[0]["source_id"] if ev_a else "unknown document"
        src_b = ev_b[0]["source_id"] if ev_b else "unknown document"
        page_a = ""
        page_b = ""

        # Try to get page numbers from evidence
        if ev_a:
            for eid, ev in self.graph.evidence.items():
                if ev.evidence_id == ev_a[0].get("evidence_id"):
                    art = self.graph.artifacts.get(f"art_{ev.source_id}")
                    if not art:
                        for a in self.graph.artifacts.values():
                            if a.source_id == ev.source_id:
                                art = a
                                break
                    if art and hasattr(art, 'pages'):
                        for pg in art.pages:
                            pg_dict = pg if isinstance(pg, dict) else {}
                            if pg_dict.get("char_start", -1) <= ev.char_start <= pg_dict.get("char_end", 999999):
                                page_a = f", Page {pg_dict.get('page_num', '?')}"
                                break

        return (
            f"{party_a}'s statement differs: "
            f"On one occasion it was stated '{(claim_a or '')[:80]}' "
            f"(Document: {src_a}{page_a}), "
            f"while on another occasion it was stated '{(claim_b or '')[:80]}' "
            f"(Document: {src_b}{page_b})."
        )

    def _classify_timeline_event(self, claim_type: ClaimType) -> str:
        mapping = {
            ClaimType.COURT_ORDER: "order",
            ClaimType.JUDICIAL_OBSERVATION: "observation",
            ClaimType.LEGAL_ARGUMENT: "argument",
            ClaimType.FACTUAL_ASSERTION: "factual",
            ClaimType.LAWYER_PROMISE: "promise",
            ClaimType.EVIDENCE_SUBMITTED: "filing",
            ClaimType.DATE_CLAIM: "factual",
            ClaimType.DECISION: "order",
            ClaimType.REVERSAL: "order",
            ClaimType.MEETING: "hearing",
        }
        return mapping.get(claim_type, "other")

    def _predicates_overlap(self, pred1: str, pred2: str) -> bool:
        p1_tokens = set(re.findall(r'[a-z]+', pred1.lower()))
        p2_tokens = set(re.findall(r'[a-z]+', pred2.lower()))
        if not p1_tokens or not p2_tokens:
            return False
        overlap = p1_tokens & p2_tokens
        return len(overlap) >= min(2, min(len(p1_tokens), len(p2_tokens)))

    def _topics_overlap(self, v1: Optional[str], v2: Optional[str]) -> bool:
        if not v1 or not v2:
            return False
        t1 = set(re.findall(r'[a-z]+', v1.lower()))
        t2 = set(re.findall(r'[a-z]+', v2.lower()))
        overlap = t1 & t2
        return len(overlap) >= 2

    def _count_hearings_since(self, date_str: Optional[str]) -> int:
        """Count hearing-related events since the given date."""
        if not date_str:
            return 0
        count = 0
        for c in self.graph.claims.values():
            if c.claim_type in (ClaimType.COURT_ORDER, ClaimType.JUDICIAL_OBSERVATION, ClaimType.MEETING):
                if c.valid_from and c.valid_from > date_str:
                    count += 1
        return count

    def _extract_topic(self, text: str) -> str:
        """Extract a topic label from observation text."""
        legal_topics = {
            "jurisdiction": ["jurisdiction", "court", "bench"],
            "evidence": ["evidence", "document", "record", "exhibit", "annexure"],
            "merits": ["merit", "case", "claim", "right", "title"],
            "procedure": ["procedure", "adjourn", "delay", "time", "date"],
            "compliance": ["compliance", "order", "direction", "comply"],
            "credibility": ["credible", "believ", "truth", "honest"],
            "property": ["property", "land", "title", "registration", "sale deed"],
            "contract": ["contract", "agreement", "terms", "breach"],
        }
        text_lower = text.lower()
        for topic, keywords in legal_topics.items():
            if any(kw in text_lower for kw in keywords):
                return topic
        return "general"
