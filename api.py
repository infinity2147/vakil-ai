"""
VAKIL AI — FastAPI Backend
============================
Serves the legal case memory system.
Upload documents → extract claims → detect contradictions → answer queries.
"""

import os, sys, json, shutil
from pathlib import Path
from typing import List, Optional
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure src paths are importable
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "extraction"))
sys.path.insert(0, str(ROOT / "src" / "dedup"))
sys.path.insert(0, str(ROOT / "src" / "retrieval"))

from src.schema import MemoryGraph, ValidityStatus, new_id
from src.legal_loader import load_legal_document
from src.extraction.legal_extractor import run_legal_extraction
from src.dedup.deduplicator import run_dedup, save_merge_log, MERGE_LOG
from src.retrieval.legal_retriever import LegalRetrievalEngine, DISCLAIMER

# ── App setup ──────────────────────────────────────────────────────────────────

app = FastAPI(title="VAKIL AI — Legal Case Memory System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
frontend_dir = ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

# ── In-memory case store ───────────────────────────────────────────────────────

CASES_DIR = ROOT / "data" / "cases"
CASES_DIR.mkdir(parents=True, exist_ok=True)

cases: dict = {}  # case_name → {"graph": MemoryGraph, "retriever": LegalRetrievalEngine, "docs": list}


class QueryRequest(BaseModel):
    question: str
    query_type: str = "free"  # free|contradictions|timeline|promises|observations
    api_key: Optional[str] = None  # OpenAI API key for AI-powered answers
    ai_provider: str = "openai"  # openai|anthropic


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Serve the frontend."""
    index_path = frontend_dir / "index.html"
    if index_path.exists():
        return HTMLResponse(content=index_path.read_text())
    return HTMLResponse(content="<h1>VAKIL AI Backend Running</h1><p>Frontend not found at frontend/index.html</p>")


@app.post("/case/upload")
async def upload_case(
    files: List[UploadFile] = File(...),
    case_name: str = Form(...),
    case_number: str = Form(""),
):
    """
    Upload legal documents for a case.
    Processes each file through the full pipeline:
    legal_loader → legal_extractor → deduplicator
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    # Create case directory
    case_dir = CASES_DIR / case_name
    case_dir.mkdir(parents=True, exist_ok=True)

    # Initialize or get existing graph
    if case_name in cases:
        graph = cases[case_name]["graph"]
        existing_docs = cases[case_name].get("docs", [])
    else:
        graph = MemoryGraph()
        existing_docs = []

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    documents = []
    errors = []

    for upload in files:
        # Save uploaded file
        file_path = case_dir / upload.filename
        with open(file_path, "wb") as f:
            content = await upload.read()
            f.write(content)

        try:
            doc = load_legal_document(str(file_path), api_key=api_key)
            doc.metadata["case_name"] = case_name
            doc.metadata["case_number"] = case_number
            if case_number:
                doc.case_number = case_number
            documents.append(doc)
        except Exception as e:
            errors.append({"file": upload.filename, "error": str(e)})

    if not documents:
        raise HTTPException(status_code=400, detail=f"No documents could be processed. Errors: {errors}")

    # Run extraction pipeline
    extraction_stats = run_legal_extraction(documents, graph, use_claude=bool(api_key))

    # Run deduplication
    dedup_stats = run_dedup(graph)

    # Build retriever
    retriever = LegalRetrievalEngine(graph)

    # Save graph
    graph_path = case_dir / "graph_final.json"
    graph.save(str(graph_path))

    merge_log_path = case_dir / "merge_log.json"
    save_merge_log(str(merge_log_path))

    # Store in memory
    all_docs = existing_docs + documents
    cases[case_name] = {
        "graph": graph,
        "retriever": retriever,
        "docs": all_docs,
        "case_number": case_number,
    }

    contradictions = sum(1 for c in graph.claims.values() if c.validity == ValidityStatus.DISPUTED)

    return {
        "status": "success",
        "case_name": case_name,
        "documents_processed": len(documents),
        "entities_found": len(graph.entities),
        "claims_extracted": len(graph.claims),
        "contradictions_found": contradictions,
        "errors": errors,
        "extraction_stats": extraction_stats,
        "dedup_stats": dedup_stats,
        "disclaimer": DISCLAIMER,
    }


@app.post("/case/{case_name}/query")
async def query_case(case_name: str, request: QueryRequest):
    """Query a case with different query types."""
    if case_name not in cases:
        raise HTTPException(status_code=404, detail=f"Case '{case_name}' not found. Upload documents first.")

    retriever = cases[case_name]["retriever"]

    if request.query_type == "contradictions":
        result = retriever.query_contradictions()
        return {"query_type": "contradictions", "results": result, "total": len(result), "disclaimer": DISCLAIMER}

    elif request.query_type == "timeline":
        result = retriever.query_timeline()
        return {"query_type": "timeline", "events": result, "total": len(result), "disclaimer": DISCLAIMER}

    elif request.query_type == "promises":
        result = retriever.query_unresolved_promises()
        return {"query_type": "promises", "unresolved": result, "total": len(result), "disclaimer": DISCLAIMER}

    elif request.query_type == "observations":
        result = retriever.query_judicial_observations()
        return {"query_type": "observations", "result": result, "disclaimer": DISCLAIMER}

    else:  # free text
        result = retriever.query_free_text(request.question)
        # If API key provided, enhance with AI answer
        if request.api_key:
            graph = cases[case_name]["graph"]
            ai_answer = _generate_ai_answer(
                request.question, result, request.api_key, request.ai_provider, graph=graph
            )
            if ai_answer:
                result["ai_answer"] = ai_answer
        return result


def _build_case_digest(graph) -> str:
    """Build a compact ~400-token summary of the entire case for LLM context."""
    from src.schema import ValidityStatus
    lines = []

    # Parties
    parties = [e for e in graph.entities.values() if e.entity_type.value == "PARTY"]
    if parties:
        lines.append("Parties: " + ", ".join(e.canonical_name for e in parties))

    # Judges
    judges = [e for e in graph.entities.values() if e.entity_type.value == "JUDGE"]
    if judges:
        lines.append("Judges: " + ", ".join(e.canonical_name for e in judges))

    # Key stats
    total = len(graph.claims)
    disputed = sum(1 for c in graph.claims.values() if c.validity == ValidityStatus.DISPUTED)
    lines.append(f"Total claims: {total}, Contradictions: {disputed}")

    # Court orders (most important — short summaries)
    orders = [c for c in graph.claims.values() if c.claim_type.value == "COURT_ORDER"]
    if orders:
        lines.append("\nCourt Orders:")
        for c in sorted(orders, key=lambda x: x.valid_from or ""):
            src = _first_source(graph, c)
            lines.append(f"- [{c.valid_from or '?'}] {c.subject_id}: {(c.object_value or c.predicate)[:120]} ({src})")

    # Judicial observations
    obs = [c for c in graph.claims.values() if c.claim_type.value == "JUDICIAL_OBSERVATION"]
    if obs:
        lines.append("\nJudicial Observations:")
        for c in sorted(obs, key=lambda x: x.valid_from or ""):
            src = _first_source(graph, c)
            lines.append(f"- {(c.object_value or c.predicate)[:130]} ({src})")

    # Factual assertions (deduplicated, top ones)
    facts = [c for c in graph.claims.values() if c.claim_type.value == "FACTUAL_ASSERTION"]
    if facts:
        seen_text = set()
        lines.append("\nKey Assertions:")
        for c in sorted(facts, key=lambda x: x.valid_from or ""):
            t = (c.object_value or c.predicate)[:80]
            short = t[:60]
            if short not in seen_text:
                seen_text.add(short)
                entity = graph.entities.get(c.subject_id)
                name = entity.canonical_name if entity else c.subject_id
                lines.append(f"- {name}: {t} [{c.validity.value}]")

    # Unresolved promises
    promises = [c for c in graph.claims.values() if c.claim_type.value == "LAWYER_PROMISE"]
    if promises:
        lines.append("\nPromises Made:")
        for c in promises[:4]:
            entity = graph.entities.get(c.subject_id)
            name = entity.canonical_name if entity else c.subject_id
            lines.append(f"- {name}: {(c.object_value or c.predicate)[:100]}")

    return "\n".join(lines)


def _first_source(graph, claim) -> str:
    """Get the source document name for a claim."""
    for eid in claim.evidence_ids[:1]:
        ev = graph.evidence.get(eid)
        if ev:
            return ev.source_id
    return "?"


def _generate_ai_answer(question: str, context: dict, api_key: str, provider: str = "openai",
                        graph=None) -> Optional[str]:
    """Use LLM to understand intent and answer from case context.

    Strategy: send a compact case digest (~400 tokens) + retriever hints,
    not raw claims. LLM understands intent naturally.
    """
    # Build compact context — retriever hints + case digest
    retriever_hints = []
    claims = context.get("claims", [])
    for c in claims[:5]:
        retriever_hints.append(
            f"- [{c.get('validity','')}] {c.get('subject','')}: {(c.get('object','') or c.get('predicate',''))[:100]}"
        )

    evidence_hints = []
    for ev in context.get("evidence", [])[:3]:
        evidence_hints.append(f"- [{ev.get('source_id','')}] \"{ev.get('excerpt','')[:80]}\"")

    # Build full case digest if graph is available (~400 tokens)
    case_digest = _build_case_digest(graph) if graph else "Case data not available."

    retriever_block = "\n".join(retriever_hints) if retriever_hints else "No direct matches found."
    evidence_block = "\n".join(evidence_hints) if evidence_hints else ""

    prompt = f"""You are VAKIL AI, a legal case document assistant. Answer the user's question naturally using the case context below.

RULES:
- Answer based on the case documents only
- Never give legal advice
- Say "statement differs" not "lying" or "wrong"
- Show both sides of contradictions equally
- Be concise and specific — cite document names
- If unsure, say so

CASE SUMMARY:
{case_digest}

RETREIVER HINTS (may be empty):
{retriever_block}
{evidence_block}

USER: {question}
ANSWER:"""

    try:
        if provider == "openai":
            import openai
            client = openai.OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=400,
                temperature=0.3,
            )
            return response.choices[0].message.content
        elif provider == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=400,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
    except Exception as e:
        print(f"AI answer generation failed: {e}")
        return None


@app.get("/case/{case_name}/graph")
async def get_graph(case_name: str):
    """Return full graph JSON for visualization."""
    if case_name not in cases:
        raise HTTPException(status_code=404, detail=f"Case '{case_name}' not found.")

    graph = cases[case_name]["graph"]

    # Build resolved edges for visualization: map claim->claim edges to entity->entity
    resolved_edges = []
    claims_by_id = dict(graph.claims)
    entities_by_id = dict(graph.entities)

    for rel in graph.relations.values():
        edge = {
            "relation_id": rel.relation_id,
            "relation_type": rel.relation_type.value,
            "from_id": rel.from_id,
            "to_id": rel.to_id,
            "attributes": rel.attributes,
        }
        # Resolve claim-to-claim edges to entity-to-entity
        if rel.from_id.startswith("clm_") and rel.to_id.startswith("clm_"):
            c1 = claims_by_id.get(rel.from_id)
            c2 = claims_by_id.get(rel.to_id)
            if c1 and c2:
                s1 = c1.subject_id if c1.subject_id != "unk" else None
                s2 = c2.subject_id if c2.subject_id != "unk" else None
                if s1 and s2 and s1 != s2:
                    edge["resolved_from"] = s1
                    edge["resolved_to"] = s2
        # Resolve doc-to-entity edges
        elif rel.from_id.startswith("doc_") and rel.to_id.startswith("ent_"):
            edge["resolved_from"] = rel.from_id  # keep doc as doc node
            edge["resolved_to"] = rel.to_id
        resolved_edges.append(edge)

    data = graph.to_dict()
    data["resolved_edges"] = resolved_edges
    return data


@app.get("/case/{case_name}/documents")
async def get_documents(case_name: str):
    """Return all documents for a case."""
    if case_name not in cases:
        raise HTTPException(status_code=404, detail=f"Case '{case_name}' not found.")

    graph = cases[case_name]["graph"]
    docs = []
    for aid, art in graph.artifacts.items():
        doc_data = {
            "artifact_id": art.artifact_id,
            "filename": art.source_id,
            "type": getattr(art, 'document_type', art.artifact_type),
            "filing_date": getattr(art, 'filing_date', '') or art.timestamp,
            "page_count": getattr(art, 'page_count', 0),
            "hash": art.content_hash,
            "metadata": art.metadata,
        }
        # Count claims sourced from this document
        claim_count = 0
        for c in graph.claims.values():
            for evid_id in c.evidence_ids:
                ev = graph.evidence.get(evid_id)
                if ev and ev.source_id == art.source_id:
                    claim_count += 1
                    break
        doc_data["claims_extracted"] = claim_count
        docs.append(doc_data)

    docs.sort(key=lambda d: d.get("filing_date", "") or "")
    return {"documents": docs, "total": len(docs)}


@app.get("/case/{case_name}/contradictions")
async def get_contradictions(case_name: str, entity: Optional[str] = Query(None)):
    """Return all DISPUTED claims with severity ranking."""
    if case_name not in cases:
        raise HTTPException(status_code=404, detail=f"Case '{case_name}' not found.")

    retriever = cases[case_name]["retriever"]
    result = retriever.query_contradictions(entity_name=entity)
    return {"contradictions": result, "total": len(result), "disclaimer": DISCLAIMER}


@app.get("/case/{case_name}/timeline")
async def get_timeline(case_name: str):
    """Return chronological event list."""
    if case_name not in cases:
        raise HTTPException(status_code=404, detail=f"Case '{case_name}' not found.")

    retriever = cases[case_name]["retriever"]
    result = retriever.query_timeline()
    return {"timeline": result, "total": len(result), "disclaimer": DISCLAIMER}


@app.get("/cases")
async def list_cases():
    """List all loaded cases."""
    result = []
    for name, data in cases.items():
        graph = data["graph"]
        contradictions = sum(1 for c in graph.claims.values() if c.validity == ValidityStatus.DISPUTED)
        result.append({
            "name": name,
            "case_number": data.get("case_number", ""),
            "documents": len(data.get("docs", [])),
            "entities": len(graph.entities),
            "claims": len(graph.claims),
            "contradictions": contradictions,
        })
    return {"cases": result}


@app.get("/case/{case_name}/stats")
async def get_stats(case_name: str):
    """Return case statistics."""
    if case_name not in cases:
        raise HTTPException(status_code=404, detail=f"Case '{case_name}' not found.")

    graph = cases[case_name]["graph"]
    stats = graph.to_dict()["stats"]

    # Count by claim type
    claim_type_counts = {}
    for c in graph.claims.values():
        ct = c.claim_type.value
        claim_type_counts[ct] = claim_type_counts.get(ct, 0) + 1

    # Count by entity type
    entity_type_counts = {}
    for e in graph.entities.values():
        et = e.entity_type.value
        entity_type_counts[et] = entity_type_counts.get(et, 0) + 1

    stats["claim_types"] = claim_type_counts
    stats["entity_types"] = entity_type_counts
    stats["contradictions"] = sum(1 for c in graph.claims.values() if c.validity == ValidityStatus.DISPUTED)

    return stats


# ── Startup event ──────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    print("=" * 60)
    print("VAKIL AI — Legal Case Memory System")
    print("=" * 60)
    print(f"Cases directory: {CASES_DIR}")

    has_api_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if has_api_key:
        print("Mode: ONLINE (Claude API key detected — enhanced extraction enabled)")
    else:
        print("Mode: OFFLINE (no API key — regex-only extraction, AI chat requires user-provided key)")

    # Load any existing saved graphs
    for case_dir in CASES_DIR.iterdir():
        if case_dir.is_dir():
            graph_file = case_dir / "graph_final.json"
            if graph_file.exists():
                try:
                    graph = _load_graph_from_json(graph_file)
                    retriever = LegalRetrievalEngine(graph)
                    cases[case_dir.name] = {
                        "graph": graph,
                        "retriever": retriever,
                        "docs": [],
                        "case_number": "",
                    }
                    print(f"  Loaded case: {case_dir.name} ({len(graph.claims)} claims)")
                except Exception as e:
                    print(f"  Failed to load {case_dir.name}: {e}")

    # Auto-process demo cases that haven't been processed yet
    demo_dir = ROOT / "data" / "demo"
    if demo_dir.exists():
        for demo_case_dir in sorted(demo_dir.iterdir()):
            if not demo_case_dir.is_dir():
                continue
            case_name = demo_case_dir.name
            if case_name in cases:
                continue  # Already loaded
            doc_files = sorted(demo_case_dir.glob("*.txt"))
            if not doc_files:
                continue

            print(f"  Processing demo case: {case_name} ({len(doc_files)} docs)...")
            try:
                graph = MemoryGraph()
                documents = []
                for f in doc_files:
                    doc = load_legal_document(str(f))
                    documents.append(doc)

                run_legal_extraction(documents, graph, use_claude=False)
                run_dedup(graph)

                # Save graph
                case_save_dir = CASES_DIR / case_name
                case_save_dir.mkdir(parents=True, exist_ok=True)
                graph.save(str(case_save_dir / "graph_final.json"))
                save_merge_log(str(case_save_dir / "merge_log.json"))

                retriever = LegalRetrievalEngine(graph)
                contradictions = sum(1 for c in graph.claims.values() if c.validity == ValidityStatus.DISPUTED)
                cases[case_name] = {
                    "graph": graph,
                    "retriever": retriever,
                    "docs": documents,
                    "case_number": "",
                }
                print(f"    {case_name}: {len(graph.entities)} entities, {len(graph.claims)} claims, {contradictions} contradictions")
            except Exception as e:
                print(f"    Failed to process {case_name}: {e}")

    print(f"Loaded {len(cases)} cases total")
    print("Ready at http://localhost:8000")
    print("=" * 60)


def _load_graph_from_json(path: Path) -> MemoryGraph:
    """Reconstruct a MemoryGraph from a saved JSON file."""
    from src.schema import Entity, Claim, Relation, Artifact, EvidencePointer
    from src.schema import EntityType, ClaimType, RelationType, ValidityStatus
    from src.legal_schema import LegalDocument

    data = json.loads(path.read_text())
    graph = MemoryGraph()

    # Entities
    for eid, edata in data.get("entities", {}).items():
        edata_copy = dict(edata)
        edata_copy["entity_type"] = EntityType(edata_copy["entity_type"])
        graph.add_entity(Entity(**edata_copy))

    # Claims
    for cid, cdata in data.get("claims", {}).items():
        cdata_copy = dict(cdata)
        cdata_copy["claim_type"] = ClaimType(cdata_copy["claim_type"])
        cdata_copy["validity"] = ValidityStatus(cdata_copy["validity"])
        graph.add_claim(Claim(**cdata_copy))

    # Relations
    for rid, rdata in data.get("relations", {}).items():
        rdata_copy = dict(rdata)
        rdata_copy["relation_type"] = RelationType(rdata_copy["relation_type"])
        graph.add_relation(Relation(**rdata_copy))

    # Artifacts — try LegalDocument first, fallback to Artifact
    for aid, adata in data.get("artifacts", {}).items():
        try:
            # Filter to only fields LegalDocument accepts
            legal_fields = {f.name for f in LegalDocument.__dataclass_fields__.values()}
            filtered = {k: v for k, v in adata.items() if k in legal_fields}
            graph.add_artifact(LegalDocument(**filtered))
        except Exception:
            try:
                graph.add_artifact(Artifact(**adata))
            except Exception:
                pass

    # Evidence
    for evid, evdata in data.get("evidence", {}).items():
        graph.add_evidence(EvidencePointer(**evdata))

    return graph


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
