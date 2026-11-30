"""M3: Temporal graph memory for QanoonArena (Group G30).

Stores facts, legal matters, dates, and statute amendment histories as a directed
graph (NetworkX DiGraph).

Features:
  - Extracts dates, case matters/topics, statute/section mentions, and parties from turns.
  - Normalizes dates and years to enable temporal reasoning.
  - Links statutes/sections to their amendment histories and years from the statutory corpus.
  - Handles explicit user fact/date corrections (e.g. 'not 3 March, it was 5 March').
  - Supplies informative retrieval hints so BM25 accurately surfaces historical
    and memory-dependent statutory sections.
  - Formats temporal knowledge chronologically, respecting token budgets.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    import networkx as nx
except ImportError:
    nx = None

from harness.common import Corpus
from .base import Memory, MemoryRead, fit_to_budget

MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

DATE_PATTERNS = [
    # 4 March 2025 or 04 March 2025 or 4th March 2025
    re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+),?\s+(\d{4})\b", re.IGNORECASE),
    # March 4, 2025
    re.compile(r"\b([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", re.IGNORECASE),
    # 2025-03-04 or 2025/03/04
    re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b"),
    # 04/03/2025 or 04-03-2025
    re.compile(r"\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b"),
]

# Statute & Section patterns
ACT_PATTERNS = [
    (re.compile(r"\b(?:pakistan penal code|ppc)\b", re.IGNORECASE), "PPC", "Pakistan Penal Code, 1860"),
    (re.compile(r"\b(?:code of civil procedure|cpc)\b", re.IGNORECASE), "CPC", "Code of Civil Procedure, 1908"),
    (re.compile(r"\bcontract act\b", re.IGNORECASE), "CA", "Contract Act, 1872"),
    (re.compile(r"\blimitation act\b", re.IGNORECASE), "LA", "Limitation Act, 1908"),
    (re.compile(r"\bspecific relief act\b", re.IGNORECASE), "SRA", "Specific Relief Act, 1877"),
    (re.compile(r"\btransfer of property act\b", re.IGNORECASE), "TPA", "Transfer of Property Act, 1882"),
    (re.compile(r"\barms act\b", re.IGNORECASE), "AA", "Arms Act, 1878"),
]

SEC_PATTERN = re.compile(r"\b(?:section|sec\.?|s\.)\s*([0-9]+[A-Za-z]*)\b", re.IGNORECASE)
DOC_ID_PATTERN = re.compile(r"\b(PPC|CPC|CA|LA|SRA|TPA|AA)-([0-9]+[A-Za-z]*)\b", re.IGNORECASE)

# Matter patterns e.g. "matter about X" or "offence of X"
MATTER_PATTERNS = [
    re.compile(r"matter about ([^.]+?)(?:\.|\bit happened\b|\bon\b|$)", re.IGNORECASE),
    re.compile(r"preparing a case note on ([^.]+?)(?:\.|$)", re.IGNORECASE),
    re.compile(r"case note on ([^.]+?)(?:\.|$)", re.IGNORECASE),
    re.compile(r"help with (?:a )?matter (?:about|regarding) ([^.]+?)(?:\.|$)", re.IGNORECASE),
]

# Correction patterns
CORRECTION_PATTERNS = [
    re.compile(r"\b(?:sorry|mistake|correction|actually|corrected|rather|not\s+([0-9A-Za-z\s]+?)\s*,\s*(?:it was|but|now)\s+([0-9A-Za-z\s]+))\b", re.IGNORECASE),
    re.compile(r"\bnot\s+([0-9]{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+\s+[0-9]{4})\b.*?\b(?:it was|but)\s+([0-9]{1,2}(?:st|nd|rd|th)?\s+[A-Za-z]+\s+[0-9]{4})\b", re.IGNORECASE),
]


def parse_date_str(text: str) -> Optional[Tuple[str, str]]:
    """Finds and parses the first matching date in text into (ISO_DATE, DISPLAY_STR)."""
    # 4 March 2025
    m = DATE_PATTERNS[0].search(text)
    if m:
        day, mon_str, year = int(m.group(1)), m.group(2).lower(), int(m.group(3))
        if mon_str in MONTH_MAP:
            mon = MONTH_MAP[mon_str]
            try:
                dt = datetime(year, mon, day)
                return dt.strftime("%Y-%m-%d"), f"{day} {m.group(2).capitalize()} {year}"
            except ValueError:
                pass

    # March 4, 2025
    m = DATE_PATTERNS[1].search(text)
    if m:
        mon_str, day, year = m.group(1).lower(), int(m.group(2)), int(m.group(3))
        if mon_str in MONTH_MAP:
            mon = MONTH_MAP[mon_str]
            try:
                dt = datetime(year, mon, day)
                return dt.strftime("%Y-%m-%d"), f"{day} {m.group(1).capitalize()} {year}"
            except ValueError:
                pass

    # 2025-03-04
    m = DATE_PATTERNS[2].search(text)
    if m:
        year, mon, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            dt = datetime(year, mon, day)
            return dt.strftime("%Y-%m-%d"), dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    # 04/03/2025
    m = DATE_PATTERNS[3].search(text)
    if m:
        day, mon, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            dt = datetime(year, mon, day)
            return dt.strftime("%Y-%m-%d"), dt.strftime("%d/%m/%Y")
        except ValueError:
            pass

    # Standalone Year e.g. "year 2020" or "in 2024"
    y = re.search(r"\b(18\d{2}|19\d{2}|20\d{2})\b", text)
    if y:
        yr = y.group(1)
        return f"{yr}-01-01", yr

    return None


class TemporalGraphMemory(Memory):
    """M3: Timeline & Temporal Graph Memory.
    
    Maintains a directed graph per session tracking:
      - Matter/Issue nodes
      - Date nodes
      - Law / Section nodes
      - Amendment nodes
      - Person / Entity nodes
    """
    code = "M3"
    backend = None
    seed = 13

    def __init__(self, corpus: Corpus | None = None):
        self.graphs: Dict[str, Any] = {}
        self.corpus = corpus or Corpus()

    def _ensure_graph(self, session_id: str):
        if session_id not in self.graphs or self.graphs[session_id] is None:
            if nx is not None:
                g = nx.DiGraph()
            else:
                g = {"nodes": {}, "edges": []}
            self.graphs[session_id] = g
        return self.graphs[session_id]

    def reset(self, session_id: str) -> None:
        self.graphs[session_id] = None

    def _get_amendments_for_doc(self, doc_id: str) -> List[Dict[str, Any]]:
        """Extracts amendment notes and years from corpus metadata."""
        if not self.corpus or not self.corpus.exists(doc_id):
            return []
        rec = self.corpus.get(doc_id)
        amended_by = rec.meta.get("amended_by") or []
        res = []
        for note in amended_by:
            # find all 4-digit years in note
            years = re.findall(r"\b(18\d{2}|19\d{2}|20\d{2})\b", note)
            most_recent_year = max([int(y) for y in years]) if years else None
            res.append({
                "note": note,
                "year": most_recent_year,
                "doc_id": doc_id,
            })
        return res

    def read(self, session_id: str, query: str, budget_tokens: int,
             count_tokens: Callable[[str], int]) -> MemoryRead:
        """Retrieves chronologically sorted facts and law amendments."""
        g = self._ensure_graph(session_id)
        items: List[Dict[str, Any]] = []
        doc_ids: Set[str] = set()
        lines: List[str] = []
        hint_terms: List[str] = []

        # If nx is available
        if nx is not None and isinstance(g, nx.DiGraph):
            # Collect matter nodes
            matters = [n for n, d in g.nodes(data=True) if d.get("type") == "matter"]
            dates = [n for n, d in g.nodes(data=True) if d.get("type") == "date"]
            laws = [n for n, d in g.nodes(data=True) if d.get("type") == "law"]
            amendments = [n for n, d in g.nodes(data=True) if d.get("type") == "amendment"]
            parties = [n for n, d in g.nodes(data=True) if d.get("type") == "party"]

            # Sort events by turn and timestamp
            # 1. State current matters & facts
            for m in matters:
                m_data = g.nodes[m]
                desc = m_data.get("description", m)
                turn = m_data.get("turn", 1)
                
                # Check when it occurred
                occurred = None
                for _, target, edge_data in g.out_edges(m, data=True):
                    if edge_data.get("rel") == "occurred_on":
                        occurred = g.nodes[target].get("display", target)
                        break

                fact_str = f"- Case fact (Turn {turn}): {desc}"
                if occurred:
                    fact_str += f" [Date of Occurrence: {occurred}]"
                lines.append(fact_str)
                items.append({"type": "matter", "desc": desc, "occurred": occurred, "turn": turn})
                hint_terms.append(desc)

            for p in parties:
                p_data = g.nodes[p]
                lines.append(f"- Involved party: {p_data.get('role', p)}")
                items.append({"type": "party", "name": p})

            # 2. Laws and amendments
            for l in laws:
                l_data = g.nodes[l]
                doc_id = l_data.get("doc_id", l)
                act_name = l_data.get("act", "")
                sec_num = l_data.get("section", "")
                doc_ids.add(doc_id)
                hint_terms.append(f"{act_name} Section {sec_num} {doc_id}")

                # Check amendments in graph
                sec_amends = []
                for _, target, edge_data in g.out_edges(l, data=True):
                    if edge_data.get("rel") == "amended_by":
                        am_data = g.nodes[target]
                        sec_amends.append((am_data.get("year") or 0, am_data.get("note", target)))

                sec_amends.sort(key=lambda x: x[0])  # chronological order
                lines.append(f"- Subject Law: {act_name} Section {sec_num} ({doc_id})")
                if sec_amends:
                    latest_yr, latest_note = sec_amends[-1]
                    lines.append(f"  * Amendment history: {len(sec_amends)} changes. Most recent change in {latest_yr}: {latest_note}")
                items.append({"type": "law", "doc_id": doc_id, "amendments": len(sec_amends)})

            # Check if query asks about amendments
            q_lower = query.lower()
            if "amend" in q_lower or "change" in q_lower or "history" in q_lower:
                for l in laws:
                    l_data = g.nodes[l]
                    doc_id = l_data.get("doc_id", l)
                    for _, target, edge_data in g.out_edges(l, data=True):
                        if edge_data.get("rel") == "amended_by":
                            am_data = g.nodes[target]
                            lines.append(f"[Amendment note for {doc_id}]: {am_data.get('note')}")

        # Budget fitting
        text = fit_to_budget(lines, budget_tokens, count_tokens)
        retrieval_hint = " ".join(dict.fromkeys(hint_terms))[:200]

        return MemoryRead(
            text=text,
            doc_ids=list(doc_ids),
            items=items,
            retrieval_hint=retrieval_hint,
        )

    def write(self, session_id: str, turn: int, user_msg: str, answer, state: dict) -> list[dict]:
        """Parses the turn and writes/updates chronological facts and law entities into the graph."""
        g = self._ensure_graph(session_id)
        written: List[Dict[str, Any]] = []

        if nx is None or not isinstance(g, nx.DiGraph):
            return written

        # 1. Check for corrections in user message
        correction_found = False
        for cpat in CORRECTION_PATTERNS:
            cm = cpat.search(user_msg)
            if cm:
                correction_found = True
                break

        # Check for date in user message
        date_info = parse_date_str(user_msg)
        if date_info:
            iso_date, display_date = date_info
            date_node = f"date:{iso_date}"
            g.add_node(date_node, type="date", iso=iso_date, display=display_date)

            if correction_found:
                # Update occurrence date on existing matters
                for n, d in list(g.nodes(data=True)):
                    if d.get("type") == "matter":
                        # remove old occurred_on edges
                        old_edges = [(u, v) for u, v, ed in g.out_edges(n, data=True) if ed.get("rel") == "occurred_on"]
                        for u, v in old_edges:
                            g.remove_edge(u, v)
                        g.add_edge(n, date_node, rel="occurred_on", turn=turn, corrected=True)
                        written.append({"action": "corrected_date", "matter": n, "date": iso_date})
            written.append({"action": "add_date", "date": iso_date})

        # 2. Extract matters/topics
        matter_text = None
        for mpat in MATTER_PATTERNS:
            mm = mpat.search(user_msg)
            if mm:
                matter_text = mm.group(1).strip()
                break

        if matter_text:
            matter_node = f"matter:{turn}"
            g.add_node(matter_node, type="matter", description=matter_text, turn=turn)
            written.append({"action": "add_matter", "desc": matter_text, "turn": turn})

            if date_info:
                iso_date, _ = date_info
                g.add_edge(matter_node, f"date:{iso_date}", rel="occurred_on", turn=turn)

        # 3. Extract party relations
        party_m = re.search(r"\b(?:my|the other person is my)\s+(neighbour|brother-in-law|business partner|former employee|friend|relative|father|brother)\b", user_msg, re.IGNORECASE)
        if party_m:
            party_role = party_m.group(1).lower()
            party_node = f"party:{party_role}"
            g.add_node(party_node, type="party", role=party_role, turn=turn)
            written.append({"action": "add_party", "role": party_role})

        # 4. Extract laws, sections, or Doc IDs mentioned by user or generated by answer
        detected_acts = []
        for pat, act_code, act_name in ACT_PATTERNS:
            if pat.search(user_msg):
                detected_acts.append((act_code, act_name))

        sec_matches = SEC_PATTERN.findall(user_msg)
        doc_id_matches = DOC_ID_PATTERN.findall(user_msg)

        # Combine explicit doc IDs
        explicit_docs = []
        for m_act, m_sec in doc_id_matches:
            explicit_docs.append(f"{m_act.upper()}-{m_sec.upper()}")

        if detected_acts and sec_matches:
            for act_code, act_name in detected_acts:
                for sec in sec_matches:
                    explicit_docs.append(f"{act_code}-{sec.upper()}")

        # Also incorporate citations generated in answer if valid
        if hasattr(answer, "citations") and answer.citations:
            for c in answer.citations:
                c_clean = c.split("@")[0].split("#")[0]
                if self.corpus and self.corpus.exists(c_clean):
                    explicit_docs.append(c_clean)

        for doc_id in set(explicit_docs):
            if self.corpus and self.corpus.exists(doc_id):
                law_node = f"law:{doc_id}"
                c_item = self.corpus.get(doc_id)
                act_name = c_item.meta.get("act", "")
                sec_num = c_item.meta.get("section", "")
                g.add_node(law_node, type="law", doc_id=doc_id, act=act_name, section=sec_num, turn=turn)
                written.append({"action": "add_law", "doc_id": doc_id})

                # Connect any active matters to this law
                for n, d in g.nodes(data=True):
                    if d.get("type") == "matter":
                        g.add_edge(n, law_node, rel="concerns", turn=turn)

                # Attach amendment history from corpus
                amendments = self._get_amendments_for_doc(doc_id)
                for idx, am in enumerate(amendments):
                    am_node = f"amendment:{doc_id}:{idx}"
                    g.add_node(am_node, type="amendment", note=am["note"], year=am["year"], doc_id=doc_id)
                    g.add_edge(law_node, am_node, rel="amended_by", year=am["year"])

        return written
