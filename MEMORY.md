# Memory Specification: M3 Temporal Graph Memory (Group G30)

## 1. Overview and Architecture
`M3` (Timeline / Temporal Graph Memory) represents a dated knowledge graph of case facts, matters, dates, and statute amendment histories. The memory enables the legal assistant to maintain state across multi-turn conversations and accurately reason about temporal conditions, statute applicability, and statutory amendments.

The memory graph is instantiated per session as a directed graph (`networkx.DiGraph`), populated dynamically in the `memory_write` node after each turn and queried in the `memory_read` node prior to document retrieval and generation.

### Graph Schema
- **Nodes**:
  - `matter`: Legal issue, offence, or subject matter described by the user (attributes: `description`, `turn`, `type="matter"`).
  - `date`: Explicit dates and calendar years extracted from dialogue (attributes: `iso`, `display`, `type="date"`).
  - `law`: Specific legal sections and statutes referenced or cited (attributes: `doc_id`, `act`, `section`, `turn`, `type="law"`).
  - `amendment`: Historical amendment notes attached to statutes from the official corpus (attributes: `note`, `year`, `doc_id`, `type="amendment"`).
  - `party`: Parties or relational entities involved in the dispute (e.g., neighbour, brother-in-law) (attributes: `role`, `turn`, `type="party"`).
- **Edges**:
  - `(matter) --occurred_on--> (date)`: Timestamps the occurrence of an offence or contract.
  - `(matter) --concerns--> (law)`: Associates the incident with relevant statutory provisions.
  - `(law) --amended_by--> (amendment)`: Carries the statutory history, enabling chronological ordering.

---

## 2. Memory Rules: What Gets Saved vs. What Is Discarded
To ensure efficiency and prevent memory pollution:
- **Saved**:
  - Extracted dates and normalized calendar representations (`YYYY-MM-DD` or year).
  - Cleaned legal matters (e.g., "offence requiring a particular intent committed by one who is intoxicated").
  - Identified acts, sections, and corpus `doc_id`s (e.g., `PPC-86`, `CA-151`, `TPA-72`).
  - Parties, relationships, and relevant case details.
  - Amendment histories and effective amendment years from the statutory corpus.
- **Never Saved**:
  - Raw retrieved passages, text chunks, and search scoring internals.
  - Conversational filler or meta-prompts (e.g., "Please keep your answer short", "This is for a moot court preparation").
  - Ungrounded or hallucinated references.

---

## 3. Date Normalization and Temporal Reasoning
Dates are extracted via robust regular expressions covering standard formats (e.g., `4 March 2025`, `March 4, 2025`, `2025-03-04`, `04/03/2025`, and standalone years). They are normalized into ISO 8601 strings (`YYYY-MM-DD`) and linked to corresponding case event nodes.

When questions regarding amendment histories arise (Type T4 questions), the memory reads statutory amendment nodes chronologically and highlights the most recent amendment year, the enactment details, and the text of the amendment notes.

---

## 4. Handling Fact and Date Corrections
If a user corrects an earlier statement (e.g., using cues such as *"not [X], it was [Y]"*, *"sorry"*, *"mistake"*), the `write` node:
1. Detects the correction marker and the updated date or entity.
2. Identifies previously established `occurred_on` edges associated with active matter nodes.
3. Drops obsolete edges and binds the matter to the newly verified date node, flagged with `corrected=True`.
4. Emits a trace item (`action: corrected_date`) documenting the graph update.

---

## 5. Token Budgeting Strategy
The system respects the maximum memory budget (`memory_budget_tokens: 768`) defined in `harness/config.yaml`.
- Chronologically ordered matter facts and subject laws are compiled into concise markdown lines.
- The `fit_to_budget` utility keeps the most critical and recent information within budget constraints.
- In addition, `MemoryRead.retrieval_hint` supplies key statutory terms (e.g., Act name and Section number) directly to the BM25 query to ensure accurate document retrieval even on short follow-up user prompts.

---

## 6. Example Conversations

### Example 1: Multi-Turn Fact and Law Retrieval (Type T3)
* **Turn 1 (User)**: "I need help with a matter about care to be taken by bailee. It happened on 4 March 2025."
  - **Memory Graph Update**: Adds `matter:1` ("care to be taken by bailee"), adds `date:2025-03-04`, edge `(matter:1) --occurred_on--> (date:2025-03-04)`.
* **Turn 2 (User)**: "The other person involved is my brother-in-law."
  - **Memory Graph Update**: Adds `party:brother-in-law`.
* **Turn 3 (User)**: "Based on what I told you at the start, which section of the Contract Act, 1872 applies to my matter?"
  - **Memory Read**: Surfaces the matter ("care to be taken by bailee") and retrieval hint "care to be taken by bailee Contract Act, 1872".
  - **Assistant Answer**: Cites Section 151 of the Contract Act, 1872 (`CA-151`).

### Example 2: Amendment History and Timeline Reasoning (Type T4)
* **Turn 1 (User)**: "I am preparing a case note on section 72 of the Transfer of Property Act, 1882."
  - **Memory Graph Update**: Adds `law:TPA-72`, pulls official amendment notes from the corpus, adds `amendment:TPA-72:0` with year `1929`.
* **Turn 2 (User)**: "Please keep your answer short."
  - **Memory Graph Update**: Conversational constraint recognized; no invalid state saved.
* **Turn 3 (User)**: "Has this section been amended? Which law made the most recent change, and in which year?"
  - **Memory Read**: Supplies amendment node details: "Rep. and subs. by Act No. XX of 1929, ss. 36-37."
  - **Assistant Answer**: Confirms amendment in 1929 by Act XX of 1929 (`TPA-72`).

### Example 3: Handling User Fact Correction
* **Turn 1 (User)**: "Someone took my mobile phone from my shop on 3 March 2025."
  - **Memory Graph Update**: Adds `matter:1` ("theft of mobile phone"), adds `date:2025-03-03`, edge `(matter:1) --occurred_on--> (date:2025-03-03)`.
* **Turn 2 (User)**: "Actually, that was a mistake. It was not 3 March, it happened on 5 March 2025."
  - **Memory Graph Update**: Correction detected. Removes edge to `date:2025-03-03` and inserts edge `(matter:1) --occurred_on--> (date:2025-03-05)` with `corrected=True`.
* **Turn 3 (User)**: "Can you confirm the date of the incident you have recorded?"
  - **Memory Read**: Returns "Case fact: theft of mobile phone [Date of Occurrence: 5 March 2025]".
  - **Assistant Answer**: Accurately reflects 5 March 2025.
