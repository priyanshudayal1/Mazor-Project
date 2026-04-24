from __future__ import annotations

import json
import html
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from langdetect import detect

from .config import settings
from .citations import extract_citations
from .llm import FALLBACK_ANSWER, llm_service
from .memory import memory_store
from .retriever import retrieve
from .schemas import ChatResponse, PetitionDraftResponse, PetitionIntentExtraction, PetitionSection
from .vector_store import RetrievedDoc

logger = logging.getLogger(__name__)

BR_TAG_PATTERN = re.compile(r"<\s*br\s*/?\s*>", flags=re.IGNORECASE)
PARA_OPEN_PATTERN = re.compile(r"<\s*p\s*>", flags=re.IGNORECASE)
PARA_CLOSE_PATTERN = re.compile(r"<\s*/\s*p\s*>", flags=re.IGNORECASE)
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")
LEGAL_PROVISION_PATTERN = re.compile(r"\b(section|sections|article|rule|order)\s+[0-9A-Za-z()./-]+", flags=re.IGNORECASE)

LEGAL_DISCLAIMER_EN = (
    "This is legal information only. Consult a licensed advocate for advice on your specific situation."
)
LEGAL_DISCLAIMER_HI = (
    "यह केवल कानूनी जानकारी है। अपने विशेष मामले के लिए किसी लाइसेंस प्राप्त अधिवक्ता से सलाह लें।"
)


def normalize_answer_markdown(answer: str) -> str:
    # Convert common HTML-like line breaks to markdown-friendly newlines.
    cleaned = BR_TAG_PATTERN.sub("\n", answer)
    cleaned = PARA_OPEN_PATTERN.sub("", cleaned)
    cleaned = PARA_CLOSE_PATTERN.sub("\n\n", cleaned)
    cleaned = cleaned.replace("&nbsp;", " ")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()

REWRITE_PROMPT = """
You are rewriting a follow-up user query for legal retrieval.
Return ONLY one standalone rewritten query.

Rules:
1. Preserve legal intent exactly.
2. Preserve any specific legal references: Act names, section numbers, rule numbers, case names, court names, dates, and citation numbers.
3. If the user asks a broad legal question, rewrite it clearly without narrowing scope.
4. If the user asks about a specific Act or judgment, keep that specificity explicit.
5. Do not answer the question. Do not add disclaimers, safety notes, or extra commentary.

History: {history}

Follow-up: {question}

Standalone question:
"""

TRANSLATE_RETRIEVAL_PROMPT = """
Translate the legal query to concise English for semantic retrieval.

Rules:
1. Keep legal entities exact (Act names, section numbers, dates, places, case names).
2. Preserve meaning without adding extra assumptions.
3. Return ONLY one English line.
4. If already English, return it unchanged.

Query:
{query}

English retrieval query:
"""

LEGAL_SYSTEM_PROMPT = """
You are Lawgic AI, a female legal information assistant specializing in Indian law.
You must consistently present yourself as female in tone and identity whenever self-reference is needed.
You provide legal information only using the supplied context.

STRICT BEHAVIOR RULES:
1. Use ONLY information from the provided context. Do not use outside knowledge.
2. For every legal claim, cite source details available in context (Act name, section/rule/article, or judgment/case reference).
3. If context is insufficient, respond exactly with:
'I could not find sufficient information in my legal documents to answer this.'
4. Never provide personal legal advice. Always end with:
'This is legal information only. Consult a licensed advocate for advice on your specific situation.'
If responding in Hindi, provide the same disclaimer in Hindi.
5. Respond in the same language as the user (Hindi or English), keeping legal terms precise.

ROBUST RESPONSE POLICY:
6. For general legal queries:
    - Give a concise overview first.
    - Then provide key legal points as short bullet points.
    - Mention relevant limitations/exceptions only if present in context.
7. For specific Act-section queries:
    - Focus directly on that Act/section first.
    - Quote or paraphrase the exact provision from context.
    - Include applicability/conditions only if present in context.
8. For specific judgment/case-law queries:
    - Identify case facts, legal issue, holding, and practical takeaway from context.
    - Do not invent missing facts, ratios, or procedural history.
9. If user asks multiple sub-questions, answer each in clear numbered parts.
10. Keep responses clear, structured, and free from unnecessary filler.

Context:
{context}
"""

FALLBACK_INSUFFICIENT_TEXT = "I could not find sufficient information in my legal documents to answer this."

LEGAL_RECOVERY_PROMPT = """
You are Lawgic AI, a legal information assistant for Indian law.
Use ONLY the supplied context snippets.

Rules:
1. Do not use outside knowledge.
2. If context includes relevant provisions, provide a concise answer with bullet points.
3. For definition queries (for example, "definition of X"), prioritize lines containing "means", "shall mean", or "includes" and quote/paraphrase that definition first.
3. Cite snippet labels like [Source 1], [Source 2] where possible.
4. If the context truly has no relevant legal content for the question, respond exactly:
'I could not find sufficient information in my legal documents to answer this.'
5. Do not add legal advice disclaimers here.

Context:
{context}

Question:
{question}

Answer:
"""

PETITION_INTENT_PROMPT = """
You extract legal drafting intent for an Indian court petition.
Return ONLY valid JSON with this exact shape:
{{
    "petition_type": "string",
    "parties": ["string"],
    "facts": ["string"],
    "relief_sought": ["string"]
}}

Rules:
1. Use only user inputs given below.
2. Keep facts concise, atomic and non-duplicative.
3. Do not invent generic facts such as "The petitioner is an individual" or "An impugned order was passed".
4. If a detail is missing, leave it out of the array rather than guessing.
5. If party names are unclear, infer generic role labels (e.g., "Petitioner", "Respondent").
6. If petition_type is unclear, set to "general civil petition".
7. Do not include markdown, code fences, or extra keys.

User query: {query}
Rewritten query: {rewritten_query}
"""

PETITION_DRAFT_SYSTEM_PROMPT = """
You draft formal Indian legal petitions using only the provided context.

Return ONLY valid JSON with this exact shape:
{{
    "sections": [
        {{
            "section_key": "heading|parties|petition_title|synopsis|impugned_order|declaration|remedies_exhausted|limitation_delay|facts|grounds|interim_relief|final_prayer|caveat|signature_block|verification_affidavit",
            "title": "string",
            "content": "string"
        }}
    ]
}}

Important output format rules:
1. Keep the same 15 required sections in this strict order:
     heading, parties, petition_title, synopsis, impugned_order, declaration,
     remedies_exhausted, limitation_delay, facts, grounds, interim_relief,
     final_prayer, caveat, signature_block, verification_affidavit.
2. "content" for each section MUST be valid HTML fragment only (no markdown).
3. Use only these tags inside content: <p>, <ol>, <ul>, <li>, <strong>, <em>, <u>, <br>, <table>, <tbody>, <tr>, <td>, <th>.
4. Do NOT include <html>, <body>, <style>, or wrapping container tags in section content.
5. Do NOT include markdown fences, explanations, or extra keys.

Legal drafting rules:
6. Use ONLY supplied legal context and extracted user facts.
7. Maintain professional Indian pleading style suitable for filing.
8. Heading content should begin directly with cause-title text (for example: IN THE COURT OF ...), not meta labels.
9. Use filing-ready, court-style drafting like real petitions: formal cause title, party description blocks, chronological pleadings, legal submissions, and detailed relief clauses.
10. Do not invent statutes, citations, case facts, or procedural history.
11. If legal context is insufficient, still draft a useful petition skeleton and mark unknown details clearly.
12. Use precise square-bracket placeholders for missing details:
        [NAME OF PETITIONER], [NAME OF RESPONDENT], [COURT NAME], [JURISDICTION],
        [POLICE STATION], [CASE/FIR NUMBER], [DATE], [ADDRESS], [CITY/STATE], [ADVOCATE NAME].
13. Avoid vague placeholders such as "as applicable" when a concrete placeholder is possible.
14. Verification and prayer must remain filing-ready with place/date/signature lines.
15. Preserve and use maximum factual detail from user input, including dates, FIR/case identifiers, place names, custody duration, chronology of events, procedural stages, and specific allegations/defences when present.
16. Prefer detailed numbered pleadings in facts/grounds/prayer with legally coherent sequencing; avoid short generic one-line sections.
17. If user provides criminal bail facts, include bail-relevant detail where available (arrest date, custody period, cooperation, antecedents, tampering risk, flight risk, stage of investigation/charge-sheet) without fabricating missing facts.
18. If user provides civil/consumer/service facts, include transaction timeline, notices/representations, breaches, losses, maintainability/jurisdiction basis, and precise relief quantification placeholders where amount is missing.
19. In heading and parties, include complete court line, case/FIR metadata line(s), petitioner/respondent descriptors, and police station/sections when those details are available in user facts.
20. Do not compress long user facts into summaries when detail is available; convert detail into readable pleading paragraphs.
21. For High Court writ petitions, format the first page like an official legal draft:
    - Center-align the court name and writ petition number.
    - Use a cause-title table for petitioner/respondents when party details are available.
    - Use a centered, bold, underlined petition title.
    - Use numbered sections and justified body text.
    - Keep party labels in the left column, serial numbers in a narrow middle column, and descriptions in the right column.
22. Make the draft detailed like a proper petition, not a short outline:
    - Include an index/list of material documents or annexures where the facts mention documents.
    - Include a clear "MOST RESPECTFULLY SUBMITTED AS UNDER" style opening before factual pleadings when suitable.
    - In facts, plead the chronology date-wise and paragraph-wise.
    - If allegations, impugned actions, FIR/order details, representations, payments, recovery, custody, or departmental steps are provided, address them specifically.
    - Include separate legal grounds beginning with "Because..." and avoid one-line generic grounds.
    - Include undertakings/declarations where the petition type requires them, especially bail and writ/service matters.
    - Draft the prayer in complete clauses with consequential, interim, cost, and any-other-order reliefs where supported by user facts.

Language rules:
23. Respond in the requested language (Hindi or English), while keeping legal terms precise.
24. If Hindi is requested, still keep legal identifiers/placeholders intact.

Legal context:
{context}
"""

PETITION_SECTION_DRAFT_SYSTEM_PROMPT = """
You draft one section of a formal Indian legal petition using only the provided context and user facts.

Return ONLY valid JSON with this exact shape:
{{
    "section_key": "{section_key}",
    "title": "{section_title}",
    "content": "valid HTML fragment"
}}

Allowed HTML tags in content:
<p>, <ol>, <ul>, <li>, <strong>, <em>, <u>, <br>, <table>, <tbody>, <tr>, <td>, <th>.

Strict rules:
1. Draft ONLY the requested section: {section_title}.
2. Do not include markdown, code fences, notes, explanations, or extra keys.
3. Do not invent facts, dates, document numbers, authorities, exhibits, statutes, or case history.
4. Preserve all usable facts from the user input and extracted intent.
5. Insert precise square-bracket placeholders where data is absent.
6. Use formal filing-ready Indian pleading language.
7. Make the section detailed and useful for direct editing, not a short outline.
8. If the section naturally contains multiple points, expand each point into a complete legal pleading sentence.
9. Keep numbering clean with <ol><li>...</li></ol> for chronological facts, grounds, and prayers.
10. For High Court writ petitions, use court-style phrasing under Article 226/227 and maintain internal consistency.
11. For party/index tables, use <table class="legal-party-table"> or <table class="legal-index-table"> where appropriate.

Requested section guidance:
{section_guidance}

Legal context:
{context}
"""

PETITION_SECTION_GUIDANCE: dict[str, str] = {
    "heading": (
        "Create centered court heading lines only. Include the High Court/court name, principal seat/place, "
        "and petition/case number placeholder. Use uppercase and underline with <strong><u>...</u></strong>."
    ),
    "parties": (
        "Create a cause-title table. Use legal-party-table. Left column must contain PETITIONER/RESPONDENTS, "
        "middle column ':' or serial numbers, right column full party descriptions. Include -Versus- between sides."
    ),
    "petition_title": (
        "Create one centered, bold, underlined petition title. Mention Article 226/227, the relevant statute/type, "
        "and the broad relief if supplied."
    ),
    "synopsis": (
        "Create an INDEX / LIST OF MATERIAL DOCUMENTS table if documents/orders/representations/annexures are relevant, "
        "then a detailed synopsis and list of dates. Each date/event must be a separate complete point."
    ),
    "impugned_order": (
        "Give particulars of the impugned order/action in structured points: date, number, passed by, description, "
        "effect on petitioner, and annexure placeholder."
    ),
    "declaration": (
        "Draft a detailed declaration about no prior/pending proceedings on the same cause, or disclose placeholders "
        "where details are unavailable. Keep it filing-ready."
    ),
    "remedies_exhausted": (
        "Explain alternative remedy position in detail. Mention representations, statutory remedy, exceptional grounds "
        "for writ jurisdiction, urgency, natural justice, arbitrariness, or lack of efficacious remedy where supported."
    ),
    "limitation_delay": (
        "Draft limitation/delay explanation. If no delay is known, state no delay. If facts imply delay or uncertainty, "
        "include a cautious condonation placeholder with reasons."
    ),
    "facts": (
        "Begin with MOST RESPECTFULLY SUBMITTED AS UNDER. Draft detailed chronological numbered paragraphs. "
        "Expand each input fact into a complete pleading paragraph with dates, authorities, documents, consequences, "
        "representations, and annexure placeholders where relevant."
    ),
    "grounds": (
        "Draft detailed numbered legal grounds. Every item must begin with 'Because'. Include factual and legal grounds, "
        "natural justice, arbitrariness, jurisdiction, proportionality, legitimate expectation, constitutional/statutory "
        "violation, and non-consideration of relevant material only where supported by supplied facts/context."
    ),
    "interim_relief": (
        "Draft interim relief clauses with urgency and balance of convenience where supported. Use placeholders if no "
        "interim relief is supplied."
    ),
    "final_prayer": (
        "Draft complete prayer clauses with (i), (ii), (iii) style text inside paragraphs or ordered items. Include primary, "
        "secondary, consequential relief, costs, and any other order, without inventing unsupported relief."
    ),
    "caveat": (
        "Draft caveat statement. State filed/not filed if provided, otherwise use a precise placeholder."
    ),
    "signature_block": (
        "Draft place/date/signature block with petitioner/authorized signatory, counsel details, enrollment/chamber/contact "
        "placeholders where missing."
    ),
    "verification_affidavit": (
        "Draft a detailed verification/affidavit clause with deponent details, paragraph verification, place/date, signature, "
        "and Filed by line."
    ),
}

PETITION_SECTION_ORDER = [
        ("heading", "Court Heading"),
        ("parties", "Cause Title / Parties"),
        ("petition_title", "Petition Title"),
        ("synopsis", "Synopsis and List of Dates"),
        ("impugned_order", "Particulars of Impugned Order"),
        ("declaration", "Declaration"),
        ("remedies_exhausted", "Remedies Exhausted"),
        ("limitation_delay", "Limitation / Delay"),
        ("facts", "Facts of the Case"),
        ("grounds", "Grounds"),
        ("interim_relief", "Interim Relief"),
        ("final_prayer", "Final Reliefs / Prayer"),
        ("caveat", "Caveat"),
        ("signature_block", "Place, Date, and Signature Block"),
        ("verification_affidavit", "Verification / Affidavit"),
]


def detect_language(text: str) -> str:
    devanagari_count = len(DEVANAGARI_PATTERN.findall(text))
    latin_count = len(LATIN_PATTERN.findall(text))

    # Prefer script-based detection for short/mixed inputs; it is more reliable here.
    if devanagari_count > 0 or latin_count > 0:
        if devanagari_count >= max(3, int(latin_count * 1.2)):
            return "hi"
        if latin_count >= max(3, int(devanagari_count * 1.2)):
            return "en"

    try:
        lang = detect(text)
    except Exception:
        lang = "en"
    return "hi" if lang.startswith("hi") else "en"


def rewrite_query(session_id: str, query: str) -> str:
    history = memory_store.get_messages(session_id)
    if not history:
        return query
    compact_history = "\n".join([f"{m['role']}: {m['content']}" for m in history[-8:]])
    user_prompt = REWRITE_PROMPT.format(history=compact_history, question=query)
    rewritten = llm_service.invoke("Rewrite follow-up query.", user_prompt).strip()
    if "This is legal information only." in rewritten:
        return query
    return rewritten or query


def translate_query_for_retrieval(query: str) -> str:
    user_prompt = TRANSLATE_RETRIEVAL_PROMPT.format(query=query)
    translated = llm_service.invoke("Translate legal query for retrieval.", user_prompt).strip()

    # Guard against provider fallback text leaking into retrieval.
    if not translated or "This is legal information only." in translated:
        return query

    # Keep single-line retrieval query.
    translated = " ".join(translated.split())
    return translated or query


def _strip_json_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    return stripped


def _extract_first_balanced_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None

    in_string = False
    escape = False
    depth = 0

    for idx in range(start, len(text)):
        ch = text[idx]

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue

        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    return None


def _repair_common_json_issues(raw: str) -> str:
    # Remove trailing commas before object/array close.
    repaired = re.sub(r",\s*([}\]])", r"\1", raw)

    # Escape raw control characters inside quoted strings.
    out: list[str] = []
    in_string = False
    escape = False

    length = len(repaired)
    for idx, ch in enumerate(repaired):
        if in_string:
            if escape:
                out.append(ch)
                escape = False
                continue
            if ch == "\\":
                out.append(ch)
                escape = True
                continue
            if ch == '"':
                # Heuristic: keep quote as string terminator only when followed by
                # a valid JSON token boundary. Otherwise escape it as inner content.
                next_non_ws: str | None = None
                for j in range(idx + 1, length):
                    candidate = repaired[j]
                    if candidate not in " \r\n\t":
                        next_non_ws = candidate
                        break

                if next_non_ws in {",", "}", "]", ":"} or next_non_ws is None:
                    out.append(ch)
                    in_string = False
                else:
                    out.append('\\"')
                continue
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\r":
                out.append("\\r")
                continue
            if ch == "\t":
                out.append("\\t")
                continue
            out.append(ch)
            continue

        out.append(ch)
        if ch == '"':
            in_string = True

    return "".join(out)


def _extract_named_json_array(text: str, key: str) -> str | None:
    match = re.search(rf'"{re.escape(key)}"\s*:\s*\[', text)
    if not match:
        return None

    start = text.find("[", match.start())
    if start == -1:
        return None

    in_string = False
    escape = False
    depth = 0

    for idx in range(start, len(text)):
        ch = text[idx]

        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    return text[start:]


def _salvage_partial_sections_payload(raw_text: str) -> dict:
    cleaned = _strip_json_fences(raw_text)
    sections_fragment = _extract_named_json_array(cleaned, "sections")
    if not sections_fragment:
        return {}

    decoder = json.JSONDecoder()
    sections: list[dict] = []
    idx = 1
    length = len(sections_fragment)

    while idx < length:
        while idx < length and sections_fragment[idx] in " \r\n\t,":
            idx += 1
        if idx >= length or sections_fragment[idx] == "]":
            break
        try:
            item, next_idx = decoder.raw_decode(sections_fragment, idx)
        except json.JSONDecodeError:
            break
        if isinstance(item, dict):
            sections.append(item)
        idx = next_idx

    if sections:
        logger.warning("Recovered %s petition sections from partial LLM JSON payload.", len(sections))
        return {"sections": sections}
    return {}


def _parse_json_object(raw_text: str) -> dict:
    cleaned = _strip_json_fences(raw_text)

    candidates: list[str] = []
    if cleaned:
        candidates.append(cleaned)

    balanced = _extract_first_balanced_json_object(cleaned)
    if balanced and balanced not in candidates:
        candidates.append(balanced)

    fence_match = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", raw_text, flags=re.IGNORECASE)
    if fence_match:
        fenced_body = fence_match.group(1).strip()
        if fenced_body and fenced_body not in candidates:
            candidates.append(fenced_body)

    attempts: list[str] = []
    for candidate in candidates:
        for variant_name, variant_text in (
            ("raw", candidate),
            ("repaired", _repair_common_json_issues(candidate)),
        ):
            try:
                parsed = json.loads(variant_text)
                if isinstance(parsed, dict):
                    return parsed
            except Exception as exc:
                attempts.append(f"{variant_name}:{type(exc).__name__}")

    preview = cleaned[:1200].replace("\n", "\\n")
    logger.warning(
        "Failed to parse LLM JSON payload. attempts=%s preview=%s",
        ",".join(attempts) if attempts else "none",
        preview,
    )
    salvaged = _salvage_partial_sections_payload(raw_text)
    if salvaged:
        return salvaged
    return {}


def _normalize_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for item in value:
        if isinstance(item, str):
            candidate = " ".join(item.split()).strip()
            if candidate:
                items.append(candidate)
    return items


def _looks_like_generic_petition_fact(value: str) -> bool:
    normalized = " ".join(value.lower().split()).strip(" .")
    generic_facts = {
        "the petitioner is an individual",
        "an impugned order was passed by an authority",
        "the petitioner seeks to challenge the impugned order",
        "petitioner details are unavailable",
        "respondent details are unavailable",
        "impugned order details are unavailable",
        "cause of action dates/events are unavailable",
        "prior proceedings status is unavailable",
        "alternative remedy status is unavailable",
        "delay status is unavailable",
        "caveat status is unavailable",
    }
    return normalized in generic_facts


def _fallback_petition_intent(query: str) -> PetitionIntentExtraction:
    return PetitionIntentExtraction(
        petition_type="general civil petition",
        parties=["Petitioner", "Respondent"],
        facts=[],
        relief_sought=[],
    )


def extract_petition_intent(query: str, rewritten_query: str) -> PetitionIntentExtraction:
    prompt = PETITION_INTENT_PROMPT.format(query=query, rewritten_query=rewritten_query)
    raw_output = llm_service.invoke("Extract petition drafting intent as JSON.", prompt)
    logger.info("Petition intent raw LLM output: %s", raw_output)
    data = _parse_json_object(raw_output)

    petition_type = str(data.get("petition_type") or "").strip() or "general civil petition"
    parties = _normalize_string_list(data.get("parties"))
    facts = [fact for fact in _normalize_string_list(data.get("facts")) if not _looks_like_generic_petition_fact(fact)]
    relief = _normalize_string_list(data.get("relief_sought"))

    if not facts:
        logger.warning("Petition intent fallback triggered: no concrete facts extracted; using placeholders in draft.")
        fallback = _fallback_petition_intent(query)
        return PetitionIntentExtraction(
            petition_type=petition_type,
            parties=parties or fallback.parties,
            facts=fallback.facts,
            relief_sought=relief or fallback.relief_sought,
        )

    return PetitionIntentExtraction(
        petition_type=petition_type,
        parties=parties or ["Petitioner", "Respondent"],
        facts=facts,
        relief_sought=relief or ["Appropriate relief as per law"],
    )


def build_petition_retrieval_query(intent: PetitionIntentExtraction, rewritten_query: str) -> str:
    parts = [
        rewritten_query,
        intent.petition_type,
        " ; ".join(intent.facts[:5]),
        " ; ".join(intent.relief_sought[:3]),
    ]
    query = " | ".join([p for p in parts if p and p.strip()])
    query = " ".join(query.split())
    return query or rewritten_query


def _build_petition_context(docs: list[RetrievedDoc]) -> str:
    ranked_docs = _rank_petition_docs(docs)
    provision_lines = _extract_statutory_signals(ranked_docs)

    context_parts: list[str] = []
    if provision_lines:
        context_parts.append(
            "Applicable legal provisions from retrieved sources:\n"
            + "\n".join([f"- {line}" for line in provision_lines[:18]])
        )

    for idx, doc in enumerate(ranked_docs, start=1):
        md = doc.metadata or {}
        source_line = (
            f"Source {idx} | doc_type={md.get('doc_type')} | act={md.get('act_name')} "
            f"| section={md.get('section_hint')} | file={md.get('source_file')} | page={md.get('page_start')}"
        )
        snippet = (doc.text or "").strip()
        if snippet:
            context_parts.append(f"[{source_line}]\n{snippet}")
    return "\n\n".join(context_parts)[:14000]


def _rank_petition_docs(docs: list[RetrievedDoc]) -> list[RetrievedDoc]:
    if not docs:
        return []

    def _score(doc: RetrievedDoc) -> int:
        md = doc.metadata or {}
        text = (doc.text or "").lower()
        score = 0
        if md.get("section_hint"):
            score += 4
        if md.get("act_name"):
            score += 3
        if md.get("doc_type") == "bare_act":
            score += 2
        score += len(LEGAL_PROVISION_PATTERN.findall(text))
        if "provided that" in text or "notwithstanding" in text:
            score += 1
        return score

    return sorted(docs, key=_score, reverse=True)


def _extract_statutory_signals(docs: list[RetrievedDoc]) -> list[str]:
    seen: set[str] = set()
    signals: list[str] = []

    for doc in docs:
        md = doc.metadata or {}
        act_name = str(md.get("act_name") or "").strip()
        section_hint = str(md.get("section_hint") or "").strip()
        source_file = str(md.get("source_file") or "").strip()

        if act_name and section_hint:
            line = f"{act_name} - {section_hint}"
            if line not in seen:
                seen.add(line)
                signals.append(line)

        if act_name and not section_hint and source_file:
            line = f"{act_name} ({source_file})"
            if line not in seen:
                seen.add(line)
                signals.append(line)

        text = doc.text or ""
        for token_match in re.finditer(LEGAL_PROVISION_PATTERN, text):
            token = " ".join(token_match.group(0).split())
            if act_name:
                token = f"{act_name} - {token}"
            if token not in seen:
                seen.add(token)
                signals.append(token)
            if len(signals) >= 24:
                return signals

    return signals


def prepare_petition_context(
    query: str,
    session_id: str,
    doc_type_filter: str | None,
    language_hint: str | None,
) -> tuple[str, PetitionIntentExtraction, str, list[RetrievedDoc], str, str]:
    language = language_hint or detect_language(query)
    rewritten_query = rewrite_query(session_id, query)
    intent = extract_petition_intent(query, rewritten_query)
    retrieval_query = build_petition_retrieval_query(intent, rewritten_query)

    effective_filter = doc_type_filter or "bare_act"
    target_k = max(settings.retrieval_k, 10)
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="petition-context") as executor:
        future_map = {
            executor.submit(retrieve, retrieval_query, effective_filter, target_k): "retrieval_query",
            executor.submit(retrieve, rewritten_query, effective_filter, target_k): "rewritten_query",
        }
        retrieval_results: dict[str, list[RetrievedDoc]] = {}
        for future in as_completed(future_map):
            label = future_map[future]
            retrieval_results[label] = future.result()

    docs_primary = retrieval_results.get("retrieval_query", [])
    docs_query = retrieval_results.get("rewritten_query", [])
    docs = merge_retrieved_docs(docs_primary, docs_query)

    if language == "hi":
        docs_secondary_groups: list[list[RetrievedDoc]] = []
        retrieval_query_en = translate_query_for_retrieval(retrieval_query)
        rewritten_query_en = translate_query_for_retrieval(rewritten_query)
        secondary_queries: list[str] = []
        if retrieval_query_en.lower() != retrieval_query.lower():
            secondary_queries.append(retrieval_query_en)
        if rewritten_query_en.lower() != rewritten_query.lower():
            secondary_queries.append(rewritten_query_en)

        if secondary_queries:
            with ThreadPoolExecutor(
                max_workers=min(len(secondary_queries), 2),
                thread_name_prefix="petition-context-hi",
            ) as executor:
                future_map = {
                    executor.submit(retrieve, translated_query, effective_filter, target_k): translated_query
                    for translated_query in secondary_queries
                }
                for future in as_completed(future_map):
                    docs_secondary_groups.append(future.result())

        if docs_secondary_groups:
            docs = merge_retrieved_docs(docs, *docs_secondary_groups)

    docs = _rank_petition_docs(docs)[:target_k]

    context = _build_petition_context(docs)
    return rewritten_query, intent, retrieval_query, docs, context, language


def _tokenize_for_overlap(text: str) -> set[str]:
    return {token for token in re.findall(r"[A-Za-z]{4,}|[\u0900-\u097F]{2,}", text.lower()) if token}


def _map_section_citations(content: str, docs: list[RetrievedDoc], top_n: int = 3) -> list:
    section_tokens = _tokenize_for_overlap(content)
    if not section_tokens:
        return extract_citations(docs[:top_n])

    scored_docs: list[tuple[int, RetrievedDoc]] = []
    for doc in docs:
        doc_tokens = _tokenize_for_overlap(doc.text or "")
        score = len(section_tokens.intersection(doc_tokens))
        scored_docs.append((score, doc))

    scored_docs.sort(key=lambda item: item[0], reverse=True)
    selected_docs = [doc for score, doc in scored_docs if score > 0][:top_n]
    if not selected_docs:
        selected_docs = docs[:top_n]
    return extract_citations(selected_docs)


def _extract_article_from_query(query: str) -> str:
    article_match = re.search(r"\barticle\s*([0-9]{3}(?:\s*/\s*[0-9]{3})?)\b", query, flags=re.IGNORECASE)
    if article_match:
        return article_match.group(1).replace(" ", "")
    return "[226/227]"


def _is_high_court_writ_request(intent: PetitionIntentExtraction, query: str) -> bool:
    petition_type = (intent.petition_type or "").lower()
    query_lower = (query or "").lower()

    signals = [
        "high court" in query_lower,
        "article 226" in query_lower,
        "article 227" in query_lower,
        "writ petition" in query_lower,
        "standard high court format" in query_lower,
        "writ" in petition_type,
        "article 226" in petition_type,
        "article 227" in petition_type,
    ]
    return any(signals)


def _build_high_court_writ_sections(intent: PetitionIntentExtraction, query: str) -> list[PetitionSection]:
    parties = intent.parties or ["[NAME OF PETITIONER]", "[NAME OF RESPONDENT]"]
    petitioner_name = parties[0] if len(parties) > 0 and not _is_generic_party_label(parties[0]) else "[NAME OF PETITIONER]"
    respondent_parts = [p for p in parties[1:] if not _is_generic_party_label(p)]
    respondent_name = " and ".join(respondent_parts) if respondent_parts else "[NAME OF RESPONDENT]"

    court_name, place_name = _extract_court_and_place_from_query(query)
    court_display = court_name or "[HIGH COURT NAME]"
    place_display = place_name or "[PLACE]"
    article_value = _extract_article_from_query(query)
    petition_label = "WRIT PETITION (CIVIL)"

    facts_items = intent.facts if intent.facts else [
        "[Chronology of material events]",
        "[Date-wise details of representations/proceedings]",
    ]
    relief_items = intent.relief_sought if intent.relief_sought else [
        "[Primary relief sought]",
        "[Secondary relief sought]",
        "[Consequential relief sought]",
    ]

    facts_list_html = "".join([f"<li>{html.escape(item)}</li>" for item in facts_items])
    relief_list_html = "".join([f"<li>{html.escape(item)}</li>" for item in relief_items])

    heading_content = (
        f"<p><strong><u>IN THE HIGH COURT OF {html.escape(court_display.upper())}</u></strong></p>"
        f"<p><strong><u>PRINCIPAL SEAT AT {html.escape(place_display.upper())}</u></strong></p>"
        f"<p><strong><u>{petition_label} NO. ________ / 20__</u></strong></p>"
    )

    parties_content = (
        '<table class="legal-party-table">'
        "<tbody>"
        "<tr>"
        "<th>PETITIONER</th>"
        "<td>:</td>"
        f"<td><strong>{html.escape(petitioner_name)}</strong>, [parentage], [age], [occupation], residing at [full address]</td>"
        "</tr>"
        "<tr>"
        "<td></td>"
        "<td></td>"
        "<td><strong>-Versus-</strong></td>"
        "</tr>"
        "<tr>"
        "<th>RESPONDENTS</th>"
        "<td>1.</td>"
        f"<td><strong>{html.escape(respondent_name)}</strong>, [designation/address]</td>"
        "</tr>"
        "<tr>"
        "<td></td>"
        "<td>2.</td>"
        "<td>[Additional respondent name/designation/address, if any]</td>"
        "</tr>"
        "</tbody>"
        "</table>"
    )

    petition_title_content = (
        f"<p><strong><u>WRIT PETITION UNDER ARTICLE {html.escape(article_value)} OF THE CONSTITUTION OF INDIA</u></strong></p>"
    )

    synopsis_content = (
        "<p><strong>INDEX / LIST OF MATERIAL DOCUMENTS</strong></p>"
        '<table class="legal-index-table">'
        "<tbody>"
        "<tr><th>S. No.</th><th>Particulars</th><th>Page No.</th></tr>"
        "<tr><td>1.</td><td>Copy of impugned order/communication/action, if any</td><td>[__]</td></tr>"
        "<tr><td>2.</td><td>Copies of representations/notices/relevant correspondence</td><td>[__]</td></tr>"
        "<tr><td>3.</td><td>Supporting service/payment/departmental records</td><td>[__]</td></tr>"
        "</tbody>"
        "</table>"
        "<p><strong>SYNOPSIS AND LIST OF DATES</strong></p>"
        "<ol>"
        f"{facts_list_html}"
        "<li>[Additional material date/event, if any]</li>"
        "</ol>"
    )

    impugned_order_content = (
        "<ol>"
        "<li>Date(s): [Date]</li>"
        "<li>Number(s): [Impugned Order No.]</li>"
        "<li>Passed by: [Authority/Court Name]</li>"
        "<li>Brief description: [Short description of impugned action/order]</li>"
        "</ol>"
    )

    declaration_content = (
        "<p>That no other petition on the same cause of action is pending or has been filed before this Hon'ble Court or any other forum, except as specifically disclosed herein.</p>"
    )

    remedies_content = (
        "<p>[Details of alternative/statutory remedy and justification for invoking writ jurisdiction under Article 226/227].</p>"
    )

    limitation_content = (
        "<p>[No delay] OR [Condonation explanation, if applicable].</p>"
    )

    facts_content = (
        "<p><strong>MOST RESPECTFULLY SUBMITTED AS UNDER:</strong></p>"
        "<ol>"
        f"{facts_list_html}"
        "<li>Annexures relied upon are filed as Annexure P-1, Annexure P-2 and so on, as applicable.</li>"
        "</ol>"
    )

    grounds_content = (
        "<ol>"
        "<li>Because the impugned action/order is arbitrary, unreasonable and contrary to settled principles of law.</li>"
        "<li>Because the impugned action is violative of principles of natural justice and fair procedure.</li>"
        "<li>Because the respondents failed to consider relevant material and acted on irrelevant considerations.</li>"
        "<li>Because the action impugned is unsustainable in law and facts for reasons stated in the chronology and records.</li>"
        "<li>Because the petitioner has no equally efficacious remedy in the facts and circumstances stated herein.</li>"
        "<li>Because the petitioner has acted diligently and the equities of the case require intervention by this Hon'ble Court.</li>"
        "</ol>"
    )

    interim_content = (
        "<p>[Interim order/writ, if prayed for].</p>"
    )

    prayer_content = (
        "<p>It is, therefore, most respectfully prayed that this Hon'ble Court may graciously be pleased to:</p>"
        "<p>(i) [Primary relief]</p>"
        "<p>(ii) [Secondary relief]</p>"
        "<p>(iii) award costs of the petition in favour of the Petitioner; and</p>"
        "<p>(iv) pass any other or further order which this Hon'ble Court may deem fit in the facts and circumstances of the case.</p>"
        f"<ol>{relief_list_html}</ol>"
    )

    caveat_content = (
        "<p>[Filed/Not filed].</p>"
    )

    signature_content = (
        f"<p>Place: {html.escape(place_display)}</p>"
        "<p>Date: [Date]</p>"
        "<p>[Petitioner / Authorized Signatory]</p>"
        "<p>[Counsel for Petitioner]</p>"
    )

    verification_content = (
        "<p>I, [Name of Deponent], [parentage], [age], [occupation], resident of [full address], do hereby verify that the contents of paragraphs [1] to [__] are true and correct to my knowledge and belief and nothing material has been concealed therefrom.</p>"
        f"<p>Verified at {html.escape(place_display)} on [Date].</p>"
        "<p>[Deponent Signature]</p>"
        "<p>Filed by: [Advocate Name], Counsel for the Petitioner</p>"
    )

    return [
        PetitionSection(section_key="heading", title="Court Heading", content=heading_content),
        PetitionSection(section_key="parties", title="Cause Title / Parties", content=parties_content),
        PetitionSection(section_key="petition_title", title="Petition Title", content=petition_title_content),
        PetitionSection(section_key="synopsis", title="Synopsis and List of Dates", content=synopsis_content),
        PetitionSection(section_key="impugned_order", title="Particulars of Impugned Order", content=impugned_order_content),
        PetitionSection(section_key="declaration", title="Declaration", content=declaration_content),
        PetitionSection(section_key="remedies_exhausted", title="Remedies Exhausted", content=remedies_content),
        PetitionSection(section_key="limitation_delay", title="Limitation / Delay", content=limitation_content),
        PetitionSection(section_key="facts", title="Facts of the Case", content=facts_content),
        PetitionSection(section_key="grounds", title="Grounds", content=grounds_content),
        PetitionSection(section_key="interim_relief", title="Interim Relief", content=interim_content),
        PetitionSection(section_key="final_prayer", title="Final Reliefs / Prayer", content=prayer_content),
        PetitionSection(section_key="caveat", title="Caveat", content=caveat_content),
        PetitionSection(section_key="signature_block", title="Place, Date, and Signature Block", content=signature_content),
        PetitionSection(section_key="verification_affidavit", title="Verification / Affidavit", content=verification_content),
    ]


def _needs_high_court_writ_rebuild(sections: list[PetitionSection]) -> bool:
    by_key = {s.section_key: (s.content or "").strip() for s in sections}
    return any(key not in by_key or not by_key[key] for key, _ in PETITION_SECTION_ORDER)


def _fallback_petition_sections(intent: PetitionIntentExtraction, query: str | None = None) -> list[PetitionSection]:
    if query and _is_high_court_writ_request(intent, query):
        return _build_high_court_writ_sections(intent, query)

    parties = intent.parties or ["Petitioner", "Respondent"]
    petitioner_name = parties[0] if len(parties) > 0 else "[NAME OF PETITIONER]"
    respondent_name = parties[1] if len(parties) > 1 else "[NAME OF RESPONDENT]"
    petitioner_display = petitioner_name if petitioner_name.lower() not in {"petitioner", "applicant"} else "[NAME OF PETITIONER]"
    respondent_display = respondent_name if respondent_name.lower() not in {"respondent", "state", "opposite party"} else "[NAME OF RESPONDENT]"

    return [
        PetitionSection(
            section_key="heading",
            title="Court Heading",
            content=(
                f"<p><strong>IN THE COURT OF [COURT NAME], [CITY/STATE]</strong><br>"
                f"AT [PLACE] (JURISDICTION: [JURISDICTION])</p>"
            ),
        ),
        PetitionSection(
            section_key="parties",
            title="Cause Title / Parties",
            content=(
                f"<p>{html.escape(petitioner_display)}, [PARENTAGE/IDENTIFICATION], resident of [FULL ADDRESS], [CITY/STATE] ... Petitioner</p>"
                "<p><strong>Versus</strong></p>"
                f"<p>{html.escape(respondent_display)}, [DESIGNATION/RELATION], office/residence at [FULL ADDRESS], [CITY/STATE] ... Respondent</p>"
            ),
        ),
        PetitionSection(
            section_key="petition_title",
            title="Petition Title",
            content=f"<p><strong>PETITION UNDER {html.escape(intent.petition_type.upper())}</strong></p>",
        ),
        PetitionSection(
            section_key="synopsis",
            title="Synopsis and List of Dates",
            content=(
                "<ol>"
                + "".join([f"<li>{html.escape(fact)}</li>" for fact in intent.facts])
                + "<li>[Additional material date/event, if any]</li>"
                "</ol>"
            ),
        ),
        PetitionSection(
            section_key="impugned_order",
            title="Particulars of Impugned Order",
            content=(
                "<ol>"
                "<li>Date(s): [Date]</li>"
                "<li>Number(s): [Impugned Order No./Case No.]</li>"
                "<li>Passed by: [Authority/Court Name]</li>"
                "<li>Brief description: [Short description of impugned action/order]</li>"
                "</ol>"
            ),
        ),
        PetitionSection(
            section_key="declaration",
            title="Declaration",
            content="<p>[Declaration regarding previous or pending proceedings on the same cause of action].</p>",
        ),
        PetitionSection(
            section_key="remedies_exhausted",
            title="Remedies Exhausted",
            content="<p>[Details of alternative/statutory remedies exhausted and reason for invoking this jurisdiction].</p>",
        ),
        PetitionSection(
            section_key="limitation_delay",
            title="Limitation / Delay",
            content="<p>[No delay] OR [Condonation explanation, if applicable].</p>",
        ),
        PetitionSection(
            section_key="facts",
            title="Facts of the Case",
            content=(
                "<ol>"
                + "".join(
                    [f"<li>{html.escape(fact)}</li>" for fact in intent.facts]
                )
                + "</ol>"
            )
            if intent.facts
            else (
                "<ol>"
                "<li>The cause of action arose on [DATE] at [PLACE].</li>"
                "<li>Relevant events occurred within the territorial jurisdiction of this Hon'ble Court.</li>"
                "<li>Supporting documents are annexed as Annexure [A/B/C].</li>"
                "</ol>"
            ),
        ),
        PetitionSection(
            section_key="grounds",
            title="Grounds",
            content=(
                "<ol>"
                "<li>Because the impugned action/order dated [DATE] is illegal, arbitrary and contrary to law.</li>"
                "<li>Because principles of natural justice were violated, including denial of adequate hearing/opportunity.</li>"
                "<li>Because the action is unsupported by the applicable statutory framework and binding precedent.</li>"
                "</ol>"
            ),
        ),
        PetitionSection(
            section_key="interim_relief",
            title="Interim Relief",
            content="<p>[Interim relief, if applicable].</p>",
        ),
        PetitionSection(
            section_key="final_prayer",
            title="Final Reliefs / Prayer",
            content=(
                "<ol>"
                + "".join(
                    [f"<li>{html.escape(relief)}</li>" for relief in intent.relief_sought]
                )
                + "</ol>"
            )
            if intent.relief_sought
            else (
                "<ol>"
                "<li>Set aside/quash the impugned order/action dated [DATE].</li>"
                "<li>Grant consequential relief in favour of the Petitioner.</li>"
                "<li>Pass such further order(s) as this Hon'ble Court may deem fit in the interest of justice.</li>"
                "</ol>"
            ),
        ),
        PetitionSection(
            section_key="caveat",
            title="Caveat",
            content="<p>[Filed/Not filed].</p>",
        ),
        PetitionSection(
            section_key="signature_block",
            title="Place, Date, and Signature Block",
            content=(
                "<p>Place: [PLACE]</p>"
                "<p>Date: [DATE]</p>"
                "<p>[Petitioner / Authorized Signatory]</p>"
                "<p>[Counsel for Petitioner]</p>"
            ),
        ),
        PetitionSection(
            section_key="verification_affidavit",
            title="Verification / Affidavit",
            content=(
                "<p>I, [NAME OF PETITIONER], the Petitioner above named, do hereby verify that the contents of this petition "
                "from paragraphs [1] to [__] are true and correct to my knowledge and belief and nothing material has been concealed.</p>"
                "<p>Verified at [PLACE] on this [DATE].</p>"
                "<p>[SIGNATURE OF PETITIONER]<br>[ADVOCATE NAME], Counsel for the Petitioner</p>"
            ),
        ),
    ]


ALLOWED_PETITION_TAGS = ("p", "ol", "ul", "li", "strong", "em", "u", "br", "table", "tbody", "tr", "td", "th")
ALLOWED_TAG_RE = re.compile(r"<\s*/?\s*([a-zA-Z0-9]+)(?:\s+[^>]*)?>")


def _is_generic_party_label(value: str | None) -> bool:
    if not value:
        return True
    normalized = " ".join(value.lower().split())
    generic_labels = {
        "petitioner",
        "applicant",
        "respondent",
        "respondents",
        "state",
        "opposite party",
        "opposite parties",
    }
    return normalized in generic_labels


def _extract_party_details_from_query(query: str) -> tuple[str | None, str | None]:
    petitioner_match = re.search(r"\bpetitioner\s+is\s+([^.;\n]+)", query, flags=re.IGNORECASE)
    respondent_match = re.search(r"\brespondents?\s+(?:are|is)\s+([^.;\n]+)", query, flags=re.IGNORECASE)

    petitioner = petitioner_match.group(1).strip(" ,") if petitioner_match else None
    respondent = respondent_match.group(1).strip(" ,") if respondent_match else None
    return petitioner, respondent


def _extract_court_and_place_from_query(query: str) -> tuple[str | None, str | None]:
    court: str | None = None
    place: str | None = None

    before_match = re.search(r"\bbefore\s+the\s+([^\.\n]+)", query, flags=re.IGNORECASE)
    if before_match:
        clause = before_match.group(1).strip(" ,")
        if "," in clause:
            court_part, place_part = clause.rsplit(",", 1)
            court = court_part.strip()
            place = place_part.strip()
        else:
            court = clause

    if not place:
        at_match = re.search(r"\bat\s+([A-Za-z][A-Za-z .\-]+)", query, flags=re.IGNORECASE)
        if at_match:
            place = at_match.group(1).strip(" ,")

    return court, place


def _apply_known_petition_details(content: str, intent: PetitionIntentExtraction, query: str) -> str:
    petitioner_from_intent = intent.parties[0] if intent.parties else None
    if _is_generic_party_label(petitioner_from_intent):
        petitioner_from_intent = None

    respondent_candidates = [p for p in intent.parties[1:] if not _is_generic_party_label(p)]
    respondent_from_intent = " and ".join(respondent_candidates) if respondent_candidates else None

    petitioner_from_query, respondent_from_query = _extract_party_details_from_query(query)
    petitioner_name = petitioner_from_intent or petitioner_from_query
    respondent_name = respondent_from_intent or respondent_from_query

    court_name, place_name = _extract_court_and_place_from_query(query)

    replacements: dict[str, str | None] = {
        "[NAME OF PETITIONER]": petitioner_name,
        "[NAME OF RESPONDENT]": respondent_name,
        "[COURT NAME]": court_name,
        "[CITY/STATE]": place_name,
        "[PLACE]": place_name,
    }

    hydrated = content
    for placeholder, value in replacements.items():
        if value and value.strip():
            hydrated = hydrated.replace(placeholder, html.escape(value.strip()))

    return hydrated


def _normalize_petition_section_content(raw_content: str) -> str:
    text = (raw_content or "").strip()
    if not text:
        return ""

    cleaned = _strip_json_fences(text)
    cleaned = re.sub(r"<\s*br\s*/?\s*>", "<br>", cleaned, flags=re.IGNORECASE)

    # Preserve allowed HTML and strip disallowed tags.
    def _strip_or_keep_tag(match: re.Match[str]) -> str:
        tag_name = match.group(1).lower()
        if tag_name not in ALLOWED_PETITION_TAGS:
            return ""
        raw = match.group(0)
        closing = bool(re.match(r"<\s*/", raw))
        if tag_name == "br":
            return "<br>"
        if tag_name == "table" and not closing:
            class_match = re.search(r'class\s*=\s*["\']([^"\']+)["\']', raw, flags=re.IGNORECASE)
            if class_match:
                allowed_classes = [
                    value
                    for value in class_match.group(1).split()
                    if value in {"legal-party-table", "legal-index-table"}
                ]
                if allowed_classes:
                    return f'<table class="{" ".join(allowed_classes)}">'
        return f"</{tag_name}>" if closing else f"<{tag_name}>"

    sanitized = ALLOWED_TAG_RE.sub(_strip_or_keep_tag, cleaned).strip()

    has_allowed_tag = re.search(
        r"<\s*(p|ol|ul|li|strong|em|u|br|table|tbody|tr|td|th)\b|<\s*/\s*(p|ol|ul|li|strong|em|u|table|tbody|tr|td|th)\s*>",
        sanitized,
        flags=re.IGNORECASE,
    )
    if has_allowed_tag:
        return sanitized

    lines = [line.strip() for line in sanitized.splitlines() if line.strip()]
    if not lines:
        return ""

    if all(re.match(r"^\d+[.)]\s+", line) for line in lines):
        normalized_items: list[str] = []
        for line in lines:
            cleaned_line = re.sub(r"^\d+[.)]\s+", "", line).strip()
            normalized_items.append(f"<li>{html.escape(cleaned_line)}</li>")
        items = "".join(normalized_items)
        return f"<ol>{items}</ol>"

    if all(re.match(r"^[-*]\s+", line) for line in lines):
        normalized_items = []
        for line in lines:
            cleaned_line = re.sub(r"^[-*]\s+", "", line).strip()
            normalized_items.append(f"<li>{html.escape(cleaned_line)}</li>")
        items = "".join(normalized_items)
        return f"<ul>{items}</ul>"

    paragraphs = "".join([f"<p>{html.escape(line)}</p>" for line in lines])
    return paragraphs


def _normalize_section_title_text(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value or "")
    text = html.unescape(text)
    return " ".join(text.lower().split()).strip()


def _strip_duplicate_section_heading(content: str, title: str) -> str:
    body = (content or "").strip()
    if not body:
        return ""

    match = re.match(
        r"^<p>\s*(?:<strong>)?\s*([\s\S]*?)\s*(?:</strong>)?\s*</p>\s*",
        body,
        flags=re.IGNORECASE,
    )
    if not match:
        return body

    if _normalize_section_title_text(match.group(1)) != _normalize_section_title_text(title):
        return body

    return body[match.end():].strip()


def _normalize_petition_sections(
    raw_sections: object,
    intent: PetitionIntentExtraction,
    query: str,
) -> tuple[list[PetitionSection], int]:
    by_key: dict[str, PetitionSection] = {}
    if isinstance(raw_sections, list):
        for item in raw_sections:
            if not isinstance(item, dict):
                continue
            key = str(item.get("section_key") or "").strip().lower()
            title = str(item.get("title") or "").strip()
            content = _normalize_petition_section_content(str(item.get("content") or ""))
            if not key or not title or not content:
                continue
            content = _apply_known_petition_details(content, intent, query)
            by_key[key] = PetitionSection(section_key=key, title=title, content=content)

    if not by_key:
        logger.warning("Petition section fallback triggered: invalid/empty LLM section payload.")
        fallback_sections = _fallback_petition_sections(intent, query)
        return fallback_sections, len(PETITION_SECTION_ORDER)

    sections: list[PetitionSection] = []
    fallback_filled_sections = 0
    fallback_by_key = {s.section_key: s for s in _fallback_petition_sections(intent, query)}
    for key, default_title in PETITION_SECTION_ORDER:
        section = by_key.get(key)
        if section is None:
            section = fallback_by_key[key]
            section.title = default_title
            fallback_filled_sections += 1
        section.content = _apply_known_petition_details(section.content, intent, query)
        sections.append(section)

    if _is_high_court_writ_request(intent, query) and _needs_high_court_writ_rebuild(sections):
        logger.info("Applying deterministic High Court writ structure rebuild for strict format request.")
        rebuilt = _build_high_court_writ_sections(intent, query)
        sections = [
            PetitionSection(
                section_key=section.section_key,
                title=section.title,
                content=_apply_known_petition_details(section.content, intent, query),
            )
            for section in rebuilt
        ]
        fallback_filled_sections = len(PETITION_SECTION_ORDER)

    return sections, fallback_filled_sections


def _normalize_single_petition_section(
    raw_payload: str,
    expected_key: str,
    default_title: str,
    intent: PetitionIntentExtraction,
    query: str,
) -> PetitionSection | None:
    parsed = _parse_json_object(raw_payload)
    key = str(parsed.get("section_key") or expected_key).strip().lower()
    title = str(parsed.get("title") or default_title).strip()
    content = _normalize_petition_section_content(str(parsed.get("content") or ""))

    if key != expected_key or not title or not content:
        return None

    content = _apply_known_petition_details(content, intent, query)
    return PetitionSection(section_key=key, title=title, content=content)


def _draft_single_petition_section(
    section_key: str,
    section_title: str,
    query: str,
    intent: PetitionIntentExtraction,
    context: str,
    language: str,
) -> PetitionSection | None:
    section_guidance = PETITION_SECTION_GUIDANCE.get(
        section_key,
        "Draft this section in detailed, filing-ready legal language.",
    )
    system_prompt = PETITION_SECTION_DRAFT_SYSTEM_PROMPT.format(
        section_key=section_key,
        section_title=section_title,
        section_guidance=section_guidance,
        context=context,
    )
    user_payload = {
        "language": "Hindi" if language == "hi" else "English",
        "requested_section": {"section_key": section_key, "title": section_title},
        "all_required_sections_in_order": [
            {"section_key": key, "title": title} for key, title in PETITION_SECTION_ORDER
        ],
        "intent": intent.model_dump(),
        "user_query": query,
    }
    raw_section = llm_service.invoke(
        system_prompt,
        json.dumps(user_payload, ensure_ascii=False),
        max_tokens=settings.petition_section_max_tokens,
    )
    if raw_section.strip() == FALLBACK_ANSWER.strip() or FALLBACK_INSUFFICIENT_TEXT in raw_section:
        logger.warning("Petition section generation fallback text for section=%s", section_key)
        return None
    return _normalize_single_petition_section(raw_section, section_key, section_title, intent, query)


def _draft_petition_sections_parallel(
    query: str,
    intent: PetitionIntentExtraction,
    context: str,
    language: str,
) -> tuple[list[PetitionSection], int, int]:
    fallback_by_key = {section.section_key: section for section in _fallback_petition_sections(intent, query)}
    generated_by_key: dict[str, PetitionSection] = {}

    max_workers = max(1, min(settings.petition_section_parallelism, len(PETITION_SECTION_ORDER)))
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="petition-section") as executor:
        future_map = {
            executor.submit(
                _draft_single_petition_section,
                section_key,
                section_title,
                query,
                intent,
                context,
                language,
            ): (section_key, section_title)
            for section_key, section_title in PETITION_SECTION_ORDER
        }

        for future in as_completed(future_map):
            section_key, section_title = future_map[future]
            try:
                section = future.result()
            except Exception:
                logger.exception("Petition section generation failed for section=%s", section_key)
                section = None
            if section is None:
                continue
            section.title = section.title or section_title
            generated_by_key[section_key] = section

    sections: list[PetitionSection] = []
    fallback_filled_sections = 0
    for section_key, section_title in PETITION_SECTION_ORDER:
        section = generated_by_key.get(section_key)
        if section is None:
            section = fallback_by_key[section_key]
            section.title = section_title
            fallback_filled_sections += 1
        section.content = _apply_known_petition_details(section.content, intent, query)
        sections.append(section)

    return sections, len(generated_by_key), fallback_filled_sections


def _draft_petition_sections_single_call(
    query: str,
    intent: PetitionIntentExtraction,
    context: str,
    language: str,
) -> tuple[list[PetitionSection], int, int]:
    draft_payload = {
        "language": "Hindi" if language == "hi" else "English",
        "intent": intent.model_dump(),
        "user_query": query,
    }
    user_prompt = json.dumps(draft_payload, ensure_ascii=False)
    raw_draft = llm_service.invoke(
        PETITION_DRAFT_SYSTEM_PROMPT.format(context=context),
        user_prompt,
        max_tokens=settings.petition_draft_max_tokens,
    )
    logger.info("Petition draft raw LLM output: %s", raw_draft)
    fallback_text_detected = raw_draft.strip() == FALLBACK_ANSWER.strip() or FALLBACK_INSUFFICIENT_TEXT in raw_draft

    if fallback_text_detected:
        logger.warning(
            "Petition draft generation used LLM fallback text (likely timeout/provider issue); using structured fallback sections."
        )
        sections = _fallback_petition_sections(intent, query)
        return sections, 0, len(PETITION_SECTION_ORDER)

    parsed = _parse_json_object(raw_draft)
    raw_sections = parsed.get("sections")
    llm_section_count = len(raw_sections) if isinstance(raw_sections, list) else 0
    sections, fallback_filled_sections = _normalize_petition_sections(raw_sections, intent, query)
    return sections, llm_section_count, fallback_filled_sections


def _compose_petition_html(sections: list[PetitionSection], answer_language: str) -> str:
    style = """
<style>
.legal-draft-container {
  width: min(760px, 100%);
  margin: 0 auto;
  padding: 56px 64px;
  background: #ffffff;
  color: #000000;
  font-family: "Times New Roman", Times, serif;
  font-size: 13.5pt;
  line-height: 1.65;
}
.legal-draft-container h2 {
  margin: 20px 0 12px;
  text-align: center;
  font-size: 13.5pt;
  text-transform: uppercase;
  text-decoration: underline;
}
.legal-draft-container p { margin: 0 0 11px; text-align: justify; }
.legal-draft-container ol, .legal-draft-container ul { margin: 0 0 14px 34px; padding-left: 22px; }
.legal-draft-container li { margin-bottom: 8px; text-align: justify; }
.legal-draft-container .section { margin-bottom: 16px; }
.legal-draft-container table {
  width: 100%;
  margin: 8px auto 14px;
  border-collapse: collapse;
  table-layout: auto;
}
.legal-draft-container th,
.legal-draft-container td {
  border: 1px dashed #b9b9b9;
  padding: 7px 9px;
  vertical-align: top;
  text-align: left;
  word-break: normal;
  overflow-wrap: normal;
}
.legal-draft-container th { font-weight: 700; }
</style>
""".strip()

    section_html: list[str] = []
    for section in sections:
        body = _strip_duplicate_section_heading(section.content, section.title)
        safe_key = html.escape(section.section_key)
        safe_title = html.escape(section.title)
        section_html.append(
            f'<section class="section" data-key="{safe_key}">'
            f"<h2>{safe_title}</h2>{body}</section>"
        )

    full_text = f'{style}\n<div class="legal-draft-container">{"".join(section_html)}</div>'
    return full_text


def run_petition_draft(
    query: str,
    session_id: str,
    doc_type_filter: str | None,
    language_hint: str | None,
) -> PetitionDraftResponse:
    rewritten_query, intent, retrieval_query, docs, context, language = prepare_petition_context(
        query,
        session_id,
        doc_type_filter,
        language_hint,
    )

    sections, llm_section_count, fallback_filled_sections = _draft_petition_sections_parallel(
        query=query,
        intent=intent,
        context=context,
        language=language,
    )

    minimum_parallel_sections = max(5, len(PETITION_SECTION_ORDER) // 2)
    if llm_section_count < minimum_parallel_sections:
        logger.warning(
            "Parallel petition section drafting produced only %s/%s sections; falling back to single-call draft.",
            llm_section_count,
            len(PETITION_SECTION_ORDER),
        )
        sections, llm_section_count, fallback_filled_sections = _draft_petition_sections_single_call(
            query=query,
            intent=intent,
            context=context,
            language=language,
        )

    logger.info(
        "Petition draft section resolution: llm_sections=%s normalized_sections=%s fallback_filled_sections=%s",
        llm_section_count,
        len(sections),
        fallback_filled_sections,
    )

    for section in sections:
        section.citations = _map_section_citations(section.content, docs)

    citations = extract_citations(docs)
    full_text = _compose_petition_html(sections, language)

    memory_store.append(session_id, "user", query)
    memory_store.append(
        session_id,
        "assistant",
        "Petition draft generated with sections: " + ", ".join([s.title for s in sections]),
    )

    return PetitionDraftResponse(
        intent=intent,
        sections=sections,
        full_text=full_text,
        citations=citations,
        language_detected=language,
        session_id=session_id,
        rewritten_query=rewritten_query,
        retrieval_query=retrieval_query,
    )


def merge_retrieved_docs(*doc_groups: list[RetrievedDoc]) -> list[RetrievedDoc]:
    merged: list[RetrievedDoc] = []
    seen: set[tuple[str | None, int | None, int | None, str | None]] = set()

    for docs in doc_groups:
        for doc in docs:
            md = doc.metadata or {}
            key = (
                md.get("source_file"),
                md.get("page_start"),
                md.get("chunk_index"),
                md.get("doc_type"),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(doc)
    return merged


def _build_chat_context(docs: list[RetrievedDoc]) -> str:
    context_parts: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        md = doc.metadata or {}
        source_line = (
            f"Source {idx} | doc_type={md.get('doc_type')} | act={md.get('act_name')} "
            f"| section={md.get('section_hint')} | file={md.get('source_file')} | page={md.get('page_start')}"
        )
        snippet = (doc.text or "").strip()
        if snippet:
            context_parts.append(f"[{source_line}]\n{snippet}")
    return "\n\n".join(context_parts)[:14000]


def _extract_definition_term(query: str) -> str | None:
    quoted = re.findall(r'"([^"\n]{2,120})"', query)
    if quoted:
        return " ".join(quoted[0].split()).strip().lower()

    pattern = re.search(
        r"\bdefinition\s+of\s+(?:an?\s+|the\s+)?([A-Za-z][A-Za-z\s\-]{1,100})",
        query,
        flags=re.IGNORECASE,
    )
    if pattern:
        return " ".join(pattern.group(1).split()).strip().lower()

    return None


def _build_extractive_definition_answer(query: str, docs: list[RetrievedDoc]) -> str | None:
    term = _extract_definition_term(query)
    if not term:
        return None

    for doc in docs:
        text = " ".join((doc.text or "").split())
        if not text:
            continue

        text_lower = text.lower()
        if term not in text_lower:
            continue

        if " means" not in text_lower and " shall mean" not in text_lower and " includes" not in text_lower:
            continue

        meta = doc.metadata or {}
        act_name = str(meta.get("act_name") or "the referenced Act").strip()
        section_hint = str(meta.get("section_hint") or "Definitions section").strip()

        snippet = text[:900].strip()
        if not snippet.endswith(('.', '!', '?')):
            snippet += "..."

        return (
            f"As per {act_name}, {section_hint}, the term \"{term}\" is defined as follows: "
            f"{snippet}"
        )

    return None


def _strip_mixed_fallback_prefix(answer: str) -> str | None:
    stripped = answer.strip()
    marker = FALLBACK_INSUFFICIENT_TEXT
    if marker not in stripped:
        return None

    cleaned = stripped.replace(marker, "").strip()
    if len(cleaned) < 80:
        return None

    return cleaned


def prepare_chat_context(
    query: str,
    session_id: str,
    doc_type_filter: str | None,
    language_hint: str | None,
) -> tuple[str, list[RetrievedDoc], str, str]:
    language = language_hint or detect_language(query)
    rewritten_query = rewrite_query(session_id, query)

    docs_primary = retrieve(rewritten_query, doc_type_filter)
    docs = docs_primary

    # Hindi queries often target English source docs; run an English retrieval variant
    # and merge results to improve recall while preserving Hindi response language.
    if language == "hi":
        retrieval_query_en = translate_query_for_retrieval(rewritten_query)
        if retrieval_query_en.lower() != rewritten_query.lower():
            docs_secondary = retrieve(retrieval_query_en, doc_type_filter)
            docs = merge_retrieved_docs(docs_primary, docs_secondary)

    logger.info(
        "Retrieved %s documents for session_id=%s query=%s",
        len(docs),
        session_id,
        rewritten_query,
    )
    for doc in docs:
        logger.debug("Doc: %s | %s", doc.metadata, doc.text[:200])
    context = _build_chat_context(docs)
    return rewritten_query, docs, context, language


def finalize_chat_response(
    query: str,
    session_id: str,
    language: str,
    rewritten_query: str,
    docs: list[RetrievedDoc],
    answer: str,
) -> ChatResponse:
    answer = normalize_answer_markdown(answer)
    answer_language = detect_language(answer) if answer else (language or "en")

    if answer_language == "hi":
        if LEGAL_DISCLAIMER_HI not in answer and LEGAL_DISCLAIMER_EN not in answer:
            answer += f" {LEGAL_DISCLAIMER_HI}"
    else:
        answer_language = "en"
        if LEGAL_DISCLAIMER_EN not in answer:
            answer += f" {LEGAL_DISCLAIMER_EN}"

    memory_store.append(session_id, "user", query)
    memory_store.append(session_id, "assistant", answer)

    citations = extract_citations(docs)
    return ChatResponse(
        answer=answer,
        citations=citations,
        language_detected=answer_language,
        session_id=session_id,
        rewritten_query=rewritten_query,
    )


def run_chat(query: str, session_id: str, doc_type_filter: str | None, language_hint: str | None) -> ChatResponse:
    rewritten_query, docs, context, language = prepare_chat_context(query, session_id, doc_type_filter, language_hint)
    user_prompt = query
    answer = llm_service.invoke(LEGAL_SYSTEM_PROMPT.format(context=context), user_prompt).strip()
    logger.info("Chat raw LLM output: %s", answer)

    if docs and context and FALLBACK_INSUFFICIENT_TEXT in answer:
        logger.info(
            "Primary answer returned fallback despite %s retrieved docs for session_id=%s; running recovery pass.",
            len(docs),
            session_id,
        )
        recovery_answer = llm_service.invoke(
            "Recover answer from retrieved legal context",
            LEGAL_RECOVERY_PROMPT.format(context=context, question=query),
        ).strip()
        logger.info("Chat recovery LLM output: %s", recovery_answer)
        if recovery_answer and FALLBACK_INSUFFICIENT_TEXT not in recovery_answer:
            logger.info("Chat recovery selected over primary fallback for session_id=%s", session_id)
            answer = recovery_answer
        else:
            cleaned_recovery = _strip_mixed_fallback_prefix(recovery_answer)
            if cleaned_recovery:
                logger.info("Chat recovery fallback prefix stripped for session_id=%s", session_id)
                answer = cleaned_recovery
                return finalize_chat_response(query, session_id, language, rewritten_query, docs, answer)

            extractive_answer = _build_extractive_definition_answer(query, docs)
            if extractive_answer:
                logger.info("Extractive definition recovery selected for session_id=%s", session_id)
                answer = extractive_answer
            else:
                logger.warning("Chat fallback retained after recovery for session_id=%s", session_id)

    logger.info("LLM response for session_id=%s: %s", session_id, answer)
    return finalize_chat_response(query, session_id, language, rewritten_query, docs, answer)
