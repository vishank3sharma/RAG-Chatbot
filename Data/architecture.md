# Architecture: HDFC Mutual Fund FAQ Assistant

**Status:** Draft  
**Source:** [PRD.md](../PRD.md)  
**Product:** Demo FAQ assistant. Facts only, one citation per answer, no investment advice.

This demo is a closed-corpus RAG app. Indexing is offline and runs as four separate phases. Answering is online and never fetches a new page.

## 1. System context

```mermaid
flowchart LR
  User[Retail user or support teammate]
  UI[Chat UI]
  API[App API]
  Index[(ChromaDB)]
  Groq[Groq LLM]
  Groww[Five public Groww pages]

  User --> UI --> API
  API --> Index
  API --> Groq
  Groww -->|offline load only| API
```

The assistant does not talk to Groww at question time. The only network call during a question is to Groq. Groww is contacted only by the loader, and only for the five allowlisted URLs.

## 2. Design rules

- One corpus: HDFC Mutual Fund on Groww, five pages, no link following.
- One embedding model for documents and queries: `all-MiniLM-L6-v2`.
- One vector store: ChromaDB, persisted on disk.
- One generator: Groq chat model `qwen/qwen3.8-27b`. The model id is read from configuration so it can be corrected without a code change.
- Answers stay inside retrieved text. They are at most three sentences, carry exactly one corpus link, and end with `Last updated from sources: <date>`.
- Buy/sell and portfolio questions never reach the generator as answerable questions.
- Personal data is rejected before it is logged, embedded, or stored.
- Returns are never calculated or compared. A performance question gets a factsheet link recorded from an allowlisted page, or the scheme page itself.

## 3. Components

| Component | Responsibility |
| --- | --- |
| Corpus allowlist | The five URLs and their page titles. The only legal fetch targets. |
| Loader | Download those pages, keep main text, record `fetched_at`. Drop anything that is not on the allowlist. |
| Chunker | Turn each saved page into fact chunks and short section chunks. |
| Embedder | Encode chunks with `all-MiniLM-L6-v2`. |
| Index | Write vectors and metadata into one Chroma collection. |
| Guardrails | Block personal data. Classify advice, performance, and factual questions. |
| Retriever | Embed the question and return the top chunks from Chroma. |
| Generator | Ask Groq for a grounded answer, or return a fixed refusal. |
| Chat API | One request path from the UI to guardrails, retrieval, and generation. |
| Chat UI | Welcome, three examples, persistent disclaimer, transcript above, input below. |

Indexing writes files between phases so each phase can be built and checked on its own.

```text
data/corpus.json          allowlist
data/raw/<id>.json        after Loading
data/chunks/chunks.jsonl  after Chunking
data/chroma/              after Embedding + Retrieval index build
```

Suggested code layout, one package per phase:

```text
pipeline/load.py
pipeline/chunk.py
pipeline/embed.py
pipeline/retrieve.py
guardrails/pii.py
guardrails/intent.py
generate/answer.py
api/chat.py
web/                 chat UI
```

## 4. Index pipeline

Each phase reads the previous phase’s artifact and writes its own. A later phase does not fetch the web.

```mermaid
flowchart TD
  Allow[corpus.json allowlist]
  Load[1 Loading]
  Raw[data/raw]
  Chunk[2 Chunking]
  Chunks[data/chunks/chunks.jsonl]
  Embed[3 Embedding]
  Vectors[in-memory vectors]
  Store[4 Retrieval index]
  Chroma[(data/chroma)]

  Allow --> Load --> Raw --> Chunk --> Chunks --> Embed --> Vectors --> Store --> Chroma
```

### 4.1 Loading

Input: `data/corpus.json` with exactly these pages.

| id | Page | URL |
| --- | --- | --- |
| `amc` | AMC overview — HDFC Mutual Fund | https://groww.in/mutual-funds/amc/hdfc-mutual-funds |
| `large-cap` | HDFC Large Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth |
| `flexi-cap` | HDFC Flexi Cap Direct Plan Growth | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth |
| `elss` | HDFC ELSS Tax Saver Fund Direct Plan Growth | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth |
| `mid-cap` | HDFC Mid Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth |

Behavior:

- HTTP GET each URL once. Do not parse links into a crawl queue. Do not fetch factsheet PDFs, scheme lists, or “related fund” URLs.
- If a redirect leaves the allowlisted URL, fail that document and do not index the other page.
- Keep the visible main content. Drop navigation, footer, scripts, and cookie banners.
- If the scheme page shows a factsheet href, store that href as metadata only. Do not download it.
- Write one JSON file per page: `id`, `title`, `url`, `fetched_at` (UTC date), `text`, optional `factsheet_url`.

`fetched_at` is the “last updated” date shown to users. It is the day that page was loaded, not a date scraped from the article.

### 4.2 Chunking

Chosen strategy: **labeled facts first, then short sections.**

Mutual-fund pages are mostly labeled fields (expense ratio, exit load, minimum SIP, lock-in, riskometer, benchmark). Those fields become their own chunks so a number is never glued to the wrong scheme. Leftover prose is split by heading.

Rules:

- Prepend `title` to every chunk so the scheme name is inside the embedded text.
- One chunk per labeled fact: label, value, and the scheme title.
- Remaining sections: target about 500 characters, 80-character overlap, split on paragraph boundaries. Do not cross a heading.
- Drop chunks that are only navigation or legal boilerplate.
- Do not create chunks from outbound link destinations.

Each line in `data/chunks/chunks.jsonl`:

| Field | Meaning |
| --- | --- |
| `chunk_id` | Stable id, `<page id>:<index>` |
| `page_id` | Allowlist id |
| `title` | Page title |
| `url` | Citation URL. Always one of the five allowlisted URLs |
| `factsheet_url` | Optional. Returned only for performance questions |
| `section` | Heading or field label |
| `text` | Text that will be embedded |
| `fetched_at` | Copied from the raw page |

### 4.3 Embedding

- Model: `sentence-transformers/all-MiniLM-L6-v2`, local, 384 dimensions.
- Input: `text` from each chunk. No other model is used for vectors.
- The query embedder in retrieval must load this same model.
- Output of this phase is the vector for each `chunk_id`, passed straight into the index write.

### 4.4 Retrieval index

- Store: persistent ChromaDB at `data/chroma/`.
- Collection: `hdfc_mf_faq`.
- Distance: cosine.
- One record per chunk. Document is `text`. Metadata is the chunk fields except the raw text body (`chunk_id`, `page_id`, `title`, `url`, `factsheet_url`, `section`, `fetched_at`).
- Rebuild replaces the collection. The index is never updated from a sixth URL.
- A build check fails if any stored `url` is outside the allowlist, or if the page count is not five.

## 5. Question path

```mermaid
sequenceDiagram
  participant UI
  participant API
  participant Guard
  participant Chroma
  participant Groq

  UI->>API: question
  API->>Guard: PII and intent
  alt personal data
    Guard-->>UI: refusal, nothing stored
  else buy / sell / portfolio
    Guard-->>UI: polite refusal plus educational link
  else performance or returns
    API->>Chroma: retrieve scheme context
    API-->>UI: factsheet or scheme link, no calculated return
  else factual
    API->>Chroma: top chunks
    API->>Groq: question plus chunks
    Groq-->>API: draft
    API-->>UI: at most 3 sentences, one citation, last-updated line
  end
```

### 5.1 Guardrails

Run before retrieval and before any write.

**Personal data.** Reject the turn if the text contains a PAN, Aadhaar number, account number, OTP, email address, or phone number. Do not write that text to logs, chat history, Chroma, or the prompt. Respond that the assistant cannot take personal data.

**Intent.**

| Intent | What happens |
| --- | --- |
| Advice | “Should I buy/sell?”, portfolio fit, allocation. Fixed refusal. No Groq call. One educational link: `https://groww.in/mutual-funds`. |
| Performance | Returns, CAGR, ranking, “which fund did better?”. Retrieve only to choose the scheme. Reply with the stored `factsheet_url` when present, otherwise the scheme page URL. No arithmetic and no comparison. |
| Factual | Continue to retrieval and generation. |

The educational link is a constant. It is not retrieved from the web at question time.

### 5.2 Retrieval

- Embed the question with `all-MiniLM-L6-v2`.
- Query `hdfc_mf_faq` for the top 4 chunks by cosine similarity.
- If the question names a scheme, prefer chunks whose `page_id` matches that scheme, then fill from the rest of the collection.
- If the best score is below 0.35, do not invent a fact. Say the approved pages do not state it, and cite the AMC overview URL.
- Pass chunk text, title, url, and `fetched_at` to the generator. Do not pass other pages.

### 5.3 Generation

- Client: Groq API. Key from `GROQ_API_KEY`. Model from `GROQ_MODEL`, default `qwen/qwen3.8-27b`.
- Low temperature so the reply stays on the chunks.
- The prompt allows only the supplied chunk text. It requires:
  - facts only
  - at most three sentences
  - exactly one markdown link, whose href is a `url` from the supplied chunks
  - a final line `Last updated from sources: <fetched_at of the cited page>`
- After the model returns, the API checks the link is one of the five corpus URLs and the body is within three sentences. If the check fails, replace the reply with a short fallback that cites the top chunk’s URL and date.
- Advice and personal-data paths do not call Groq.

### 5.4 What is stored on a question

- Session transcript in memory for the open browser session.
- Rejected personal-data messages are omitted from that transcript.
- No account system, no user database, no server-side history.

## 6. Chat UI

Single page, chat layout.

- Transcript scrolls above a fixed input.
- First view: a welcome line, three example questions, and the disclaimer **Facts-only. No investment advice.**
- The disclaimer stays visible after the first message.
- Example questions send as normal factual queries, for example expense ratio, ELSS lock-in, and minimum SIP for schemes in the corpus.
- Each assistant message shows the answer and one source link. The link is text, not only a URL buried in a paragraph.
- Visual tone: a professional Groww-like surface. Clear type, restrained color, readable measure. No dashboard of returns.

For the demo, a collapsed “Answer path” on each factual reply lists the phase results: pages in the index, retrieved `chunk_id`s, and the cited URL. That is how Loading, Chunking, Embedding, and Retrieval stay visible without changing the answer itself.

## 7. Configuration

| Name | Role |
| --- | --- |
| `GROQ_API_KEY` | Groq credential. Environment only, never written into the repo. |
| `GROQ_MODEL` | Defaults to `qwen/qwen3.8-27b`. |
| `CHROMA_PATH` | Defaults to `data/chroma`. |
| `EMBEDDING_MODEL` | Fixed to `sentence-transformers/all-MiniLM-L6-v2`. |
| `EDUCATIONAL_LINK` | `https://groww.in/mutual-funds`. |

## 8. Build and run

1. **Loading** writes `data/raw/`.
2. **Chunking** writes `data/chunks/chunks.jsonl`.
3. **Embedding** encodes those chunks.
4. **Retrieval** creates the Chroma collection and runs the allowlist check.
5. The API serves the chat UI and the question path against that collection.

Phases 1–4 are separate commands. The API does not run them on each question.

## 9. Failure behavior

| Situation | Result |
| --- | --- |
| Allowlisted page fails to load | Index build stops for that page and reports it. The collection is not swapped in until all five pages exist. |
| Redirect off the allowlist | That fetch is a failure. The other URL is not stored. |
| Question includes personal data | Refusal. Nothing persisted. |
| Buy, sell, or portfolio question | Polite refusal and the educational link. |
| Returns or comparison question | Factsheet or scheme link. No computed performance. |
| Weak retrieval | “Not stated on the approved pages,” plus the AMC overview link. |
| Groq error or invalid citation | Fallback sentence citing the top chunk’s corpus URL and `fetched_at`. |

## 10. Mapping to the PRD

| PRD requirement | Where it lives |
| --- | --- |
| Five pages only, no internal scraping | Allowlist and loader |
| Loading, Chunking, Embedding, Retrieval as phases | `pipeline/load.py`, `chunk.py`, `embed.py`, `retrieve.py` and the `data/` artifacts |
| `all-MiniLM-L6-v2` and ChromaDB | Embedder and `data/chroma` |
| Groq `qwen/qwen3.8-27b` | Generator |
| One citation, three sentences, last-updated line | Generator prompt and post-check |
| No advice | Intent guard, no generation |
| No performance claims | Performance branch uses `factsheet_url` metadata only |
| No personal data | PII guard before storage |
| Chat UI, examples, disclaimer | `web/` |
