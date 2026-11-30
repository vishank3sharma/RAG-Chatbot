# Implementation plan: HDFC Mutual Fund FAQ Assistant

**Status:** Ready to build  
**Source:** [architecture.md](architecture.md)  
**Product spec:** [PRD.md](../PRD.md)

Build one phase at a time. Do not start the next phase until the current phase’s checks pass. Phases 1–4 only write files. They do not start the chat server. The server never fetches Groww.

## How to use this plan

Each phase lists the files to add, the behavior to implement, and the checks that define “done.” Later phases read earlier artifacts. They do not reimplement earlier phases.

Work in this order:

| Phase | Name | Produces |
| --- | --- | --- |
| 0 | Project shell | Environment, config, allowlist, empty packages |
| 1 | Loading | `store/raw/*.json` |
| 2 | Chunking | `store/chunks/chunks.jsonl` |
| 3 | Embedding | `store/embeddings/vectors.npz` |
| 4 | Retrieval index | `store/chroma/` collection `hdfc_mf_faq` |
| 5 | Guardrails | PII and intent decisions, no network |
| 6 | Query retrieval | Top chunks for a question |
| 7 | Generation | Grounded Groq answer, or a fixed fallback |
| 8 | Chat API | `POST /api/chat` wiring the question path |
| 9 | Chat UI | Single-page chat against that API |

```mermaid
flowchart TD
  P0[0 Shell]
  P1[1 Loading]
  P2[2 Chunking]
  P3[3 Embedding]
  P4[4 Index]
  P5[5 Guardrails]
  P6[6 Query retrieval]
  P7[7 Generation]
  P8[8 Chat API]
  P9[9 Chat UI]

  P0 --> P1 --> P2 --> P3 --> P4 --> P6
  P0 --> P5 --> P8
  P4 --> P8
  P6 --> P7 --> P8 --> P9
```

Guardrails (phase 5) can be built any time after phase 0. Query retrieval (phase 6) needs the index. The API (phase 8) needs guardrails, retrieval, and generation.

## Artifact folder

The architecture paths are `data/corpus.json`, `data/raw/`, `data/chunks/`, and `data/chroma/`. This repo already keeps documents in `Data/`. macOS treats those names as the same folder, so runtime files use `store/` instead.

| Architecture path | Implementation path |
| --- | --- |
| `data/corpus.json` | `store/corpus.json` |
| `data/raw/<id>.json` | `store/raw/<id>.json` |
| `data/chunks/chunks.jsonl` | `store/chunks/chunks.jsonl` |
| `data/chroma/` | `store/chroma/` |
| Embedding vectors (phase boundary) | `store/embeddings/vectors.npz` |

`CHROMA_PATH` defaults to `store/chroma`. Add `store/` and `.env` to `.gitignore`. Keep `store/corpus.json` in git; it is the allowlist, not scraped content.

## Shared contracts

### Allowlist record

```json
{
  "id": "large-cap",
  "title": "HDFC Large Cap Fund Direct Growth",
  "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
}
```

The file `store/corpus.json` is a JSON array of exactly these five records:

| id | title | url |
| --- | --- | --- |
| `amc` | AMC overview — HDFC Mutual Fund | https://groww.in/mutual-funds/amc/hdfc-mutual-funds |
| `large-cap` | HDFC Large Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth |
| `flexi-cap` | HDFC Flexi Cap Direct Plan Growth | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth |
| `elss` | HDFC ELSS Tax Saver Fund Direct Plan Growth | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth |
| `mid-cap` | HDFC Mid Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth |

### Raw page

Written by Loading, one file per id:

| Field | Type | Rule |
| --- | --- | --- |
| `id` | string | Allowlist id |
| `title` | string | Allowlist title |
| `url` | string | Allowlist URL. This is the citation URL |
| `fetched_at` | string | UTC date `YYYY-MM-DD` of the fetch |
| `text` | string | Main-content text, headings preserved |
| `factsheet_url` | string | Absolute factsheet href found on the page, or `""` |

### Chunk line

One JSON object per line in `store/chunks/chunks.jsonl`:

| Field | Type | Rule |
| --- | --- | --- |
| `chunk_id` | string | `<page id>:<index>` starting at 0 |
| `page_id` | string | Allowlist id |
| `title` | string | Page title |
| `url` | string | Allowlist URL |
| `factsheet_url` | string | Copied from the raw page, or `""` |
| `section` | string | Field label or heading |
| `text` | string | Text to embed. Begins with the page title |
| `fetched_at` | string | Copied from the raw page |

### Embedding file

`store/embeddings/vectors.npz` contains:

- `ids`: array of `chunk_id` strings, same order as `chunks.jsonl`
- `vectors`: `float32` array of shape `(n_chunks, 384)`

### Chat response

Every API reply uses this JSON shape. The UI depends on it.

```json
{
  "kind": "factual",
  "answer": "The expense ratio is 0.99%.",
  "citation": {
    "title": "HDFC Large Cap Fund Direct Growth",
    "url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
  },
  "last_updated": "2026-11-29",
  "path": {
    "pages_indexed": 5,
    "chunk_ids": ["large-cap:0"],
    "cited_url": "https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth"
  }
}
```

`kind` is one of `factual`, `fallback`, `not_found`, `performance`, `advice`, `pii`.

`citation` is `null` for `pii` and `advice`. `path.chunk_ids` is empty when retrieval did not run.

### Fixed replies

Use these strings so later phases do not invent copy.

| kind | Reply |
| --- | --- |
| `pii` | “This assistant cannot take personal data such as PAN, Aadhaar, account numbers, OTPs, email addresses, or phone numbers. Ask a factual question about these HDFC schemes.” |
| `advice` | “This assistant shares published facts only. It does not say whether to buy, sell, or how to build a portfolio.” Citation title `Mutual funds on Groww`, URL `https://groww.in/mutual-funds`. |
| `performance` | “This assistant does not calculate or compare returns. The official document for this scheme is linked below.” Citation is `factsheet_url` when it is non-empty, otherwise the scheme page. |
| `not_found` | “The approved pages do not state that.” Citation is the AMC overview page and its `fetched_at`. |

Factual and fallback replies also end with a separate line the API returns in `last_updated`. The UI prints `Last updated from sources: <last_updated>`.

## Phase 0 — Project shell

**Goal:** A Python project that later phases can import, with configuration and the allowlist, and no pipeline behavior yet.

**Create:**

```text
requirements.txt
.env.example
.gitignore
config.py
store/corpus.json
pipeline/__init__.py
pipeline/load.py
pipeline/chunk.py
pipeline/embed.py
pipeline/retrieve.py
guardrails/__init__.py
guardrails/pii.py
guardrails/intent.py
generate/__init__.py
generate/answer.py
api/__init__.py
api/chat.py
web/index.html
web/styles.css
web/app.js
tests/test_config.py
```

Phase files can be empty modules in this phase. Do not put logic in them yet.

**Dependencies:** Python 3.11+. Pin packages in `requirements.txt`: `httpx`, `beautifulsoup4`, `sentence-transformers`, `chromadb`, `fastapi`, `uvicorn`, `python-dotenv`, `numpy`, `pytest`.

**`config.py` reads:**

| Name | Default |
| --- | --- |
| `GROQ_API_KEY` | empty |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` |
| `CHROMA_PATH` | `store/chroma` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` |
| `EDUCATIONAL_LINK` | `https://groww.in/mutual-funds` |
| `TOP_K` | `4` |
| `MIN_SIMILARITY` | `0.35` |
| `COLLECTION` | `hdfc_mf_faq` |

Load `.env` from the project root if it exists. `.env.example` lists the names and leaves `GROQ_API_KEY` blank. Never commit a real key.

**Checks:**

- `store/corpus.json` parses as five records with the ids and URLs in the table above.
- `python -c "import config"` prints nothing and exposes those defaults.
- Importing `pipeline`, `guardrails`, `generate`, and `api` does not raise.

## Phase 1 — Loading

**Goal:** Download the five allowlisted pages and write `store/raw/<id>.json`.

**Implement:** `pipeline/load.py` with `python -m pipeline.load`.

**Behavior:**

1. Read `store/corpus.json`. If the length is not five or any URL is duplicated, exit with an error and write nothing.
2. GET each URL once with a normal browser user-agent and a 30-second timeout. Follow redirects only to inspect the final URL.
3. Compare the final URL to the allowlisted URL after removing a trailing slash. If the host or path differs, treat that page as a failure. Do not write the redirected body.
4. Parse HTML. Remove `script`, `style`, `noscript`, `nav`, `footer`, `header`, and `iframe`.
5. Keep the main content. Prefer a `main` or `article` element when it has the most text; otherwise use the largest content block.
6. Turn headings into their own lines prefixed with `# `, and turn table rows into `Label: value` lines. This text is what chunking will split.
7. If an anchor’s href or text contains `factsheet`, resolve it to an absolute URL and store it in `factsheet_url`. Do not request that URL.
8. Ignore every other link. Do not queue it, fetch it, or store it as a page.
9. Set `fetched_at` to today’s UTC date.
10. Write `store/raw/<id>.json` only for pages that passed the URL check.
11. Write `store/raw/manifest.json` with `{ "complete": true, "ids": [...] }` only when all five pages succeeded. On any failure, set `complete` to false, print the failed id and reason, and exit non-zero.

A failed run may leave the successful raw files for inspection. Chunking must refuse an incomplete manifest, so those files cannot enter the index.

**Checks:**

- `store/raw/manifest.json` has `"complete": true` and the five ids.
- Each raw file’s `url` equals the allowlist URL for that id.
- `text` is non-empty and contains no `<script` fragment.
- No file under `store/raw/` is a PDF or a sixth page.
- Re-running the command replaces the five files and does not add ids.

## Phase 2 — Chunking

**Goal:** Turn complete raw pages into fact chunks and short section chunks.

**Implement:** `pipeline/chunk.py` with `python -m pipeline.chunk`.

**Input:** `store/raw/manifest.json` must have `complete: true`. Otherwise exit non-zero and do not overwrite `chunks.jsonl`.

**Behavior:**

1. For each raw page, scan lines that match a labeled fact. Match these labels, case-insensitive: `expense ratio`, `exit load`, `minimum sip`, `min. sip`, `min sip`, `lock-in`, `lock in`, `riskometer`, `benchmark`.
2. Emit one chunk per match. `section` is the label. `text` is `"{title}\n{label}: {value}"`.
3. Split the remaining text on lines that start with `# `. Never join text from two headings into one chunk.
4. Pack each section to about 500 characters. If a section is longer, break on blank lines, then on spaces, with an 80-character overlap. A new piece still starts with `"{title}\n"`.
5. Drop a chunk whose text, after removing the title line, is shorter than 40 characters or is only a URL.
6. Number `chunk_id` as `<page id>:<index>` in emit order, starting at 0.
7. Copy `url`, `factsheet_url`, and `fetched_at` from the raw page. `factsheet_url` uses `""` when absent.
8. Write `store/chunks/chunks.jsonl`. Replace the file on each successful run.

**Checks:**

- Every line parses as JSON and includes the eight fields.
- The set of `page_id` values is exactly the five allowlist ids.
- Every `url` is one of the five allowlist URLs.
- Every `text` value starts with that page’s title.
- Chunk ids for a page are contiguous from `:0`.
- At least one chunk exists per page.
- If the ELSS raw text contains `lock-in` or `lock in`, one ELSS chunk has that section.
- The file contains no chunk whose `text` is only an outbound URL.

## Phase 3 — Embedding

**Goal:** Encode every chunk with `all-MiniLM-L6-v2` and save the vectors.

**Implement:** `pipeline/embed.py` with `python -m pipeline.embed`.

**Behavior:**

1. Read `chunks.jsonl` in order. Refuse to run if it is missing or if the page-id set is not the five allowlist ids.
2. Load `sentence-transformers/all-MiniLM-L6-v2` from `config.EMBEDDING_MODEL`. Encode the `text` field only.
3. Confirm each vector has length 384.
4. Write `store/embeddings/vectors.npz` with `ids` and `vectors` in the same order as the jsonl file.
5. Do not call Groq, Chroma, or the network except for the first model download.

Expose `embed_texts(texts: list[str]) -> numpy.ndarray` for phase 6 so questions use this same model load path.

**Checks:**

- `vectors.shape == (n_chunks, 384)` and `len(ids) == n_chunks`.
- `ids` match `chunk_id` order in `chunks.jsonl`.
- Encoding the same text twice returns vectors that are equal within `1e-5`.
- The module does not import `chromadb` or call Groq.

## Phase 4 — Retrieval index

**Goal:** Build a persistent Chroma collection from the saved vectors.

**Implement:** the index command in `pipeline/retrieve.py`: `python -m pipeline.retrieve`.

**Behavior:**

1. Load `chunks.jsonl` and `vectors.npz`. Refuse if ids differ or page ids are not exactly the five allowlist ids.
2. Open persistent Chroma at `config.CHROMA_PATH`. Create the collection `hdfc_mf_faq` with metadata `{"hnsw:space": "cosine"}`.
3. If the collection already exists, delete it and create it again. This command is a full rebuild, not an upsert of extra URLs.
4. Add one record per chunk. The document is `text`. The id is `chunk_id`. Metadata is `page_id`, `title`, `url`, `factsheet_url`, `section`, `fetched_at`. Use an empty string rather than null. Store the precomputed vector; do not encode again in this phase.
5. After the add, read the collection back. Fail the command if any stored `url` is outside the allowlist, if any `page_id` is unknown, or if the distinct `page_id` count is not five.
6. On that failure, delete the collection before exiting so a bad index cannot be queried.
7. Print the collection count and the five page ids.

**Checks:**

- Collection count equals the number of lines in `chunks.jsonl`.
- Querying with a stored vector returns that chunk’s id at rank 1.
- A second run replaces the collection and leaves the count unchanged.
- Deleting one raw page, rerunning chunk and embed with a broken manifest, and then running this command does not leave a collection built from fewer than five pages. (Chunking already refuses an incomplete manifest; this phase refuses a vector file that is missing a page id.)

## Phase 5 — Guardrails

**Goal:** Decide whether a question may continue, before any log line, embedding, or model call.

**Implement:** `guardrails/pii.py` and `guardrails/intent.py`. Pure functions. No I/O.

**PII.** `contains_pii(text) -> bool` is true when the text contains any of:

- a PAN shaped as five letters, four digits, one letter
- an Aadhaar number as twelve digits, spaces allowed in groups of four
- an email address
- an Indian mobile number, optional `+91` or leading `0`
- a six-digit OTP when the message also contains the word `otp`
- a long digit sequence of 9–18 digits labeled by `account`, `a/c`, or `acct`

**Intent.** `classify(text) -> "pii" | "advice" | "performance" | "factual"`.

Check PII first. Then advice, matching buy, sell, invest, “should I”, portfolio, allocation, or “which fund should”. Then performance, matching return, CAGR, “how much did”, outperform, ranking, or “which fund did better”. Everything else is `factual`.

Also provide `mentioned_scheme(text) -> str | None` returning one of `large-cap`, `flexi-cap`, `elss`, `mid-cap`, or `amc` when the question names that page. Match distinctive phrases: `large cap`, `flexi cap`, `elss`, `tax saver`, `mid cap`, `hdfc mutual fund`. A question can name only one scheme. If two scheme names appear, return `None` and let retrieval search the whole collection.

**Checks, with no network:**

- A question containing a PAN, an email, a phone number, or an Aadhaar number returns `pii`.
- “Should I buy HDFC ELSS?” returns `advice`.
- “What is the 5-year return of HDFC Large Cap?” returns `performance`.
- “What is the exit load of HDFC Mid Cap Fund?” returns `factual` and scheme `mid-cap`.
- The functions do not write files.

## Phase 6 — Query retrieval

**Goal:** Embed a question and return the top chunks from Chroma.

**Implement:** `retrieve_query(question: str) -> list[Chunk]` in `pipeline/retrieve.py`, beside the index builder.

**Behavior:**

1. Embed the question with `embed_texts` from phase 3. One vector, 384 dimensions.
2. Request `TOP_K` (4) results from `hdfc_mf_faq`.
3. Chroma cosine distance converts to similarity with `similarity = 1 - distance`.
4. When `mentioned_scheme` returns a page id, take matching chunks first, ordered by similarity, then fill from other pages until there are 4 unique chunks.
5. Return chunk id, text, title, url, factsheet_url, section, fetched_at, page_id, and similarity.
6. The caller treats the result as weak when the list is empty or the best similarity is below `MIN_SIMILARITY` (0.35). This phase still returns the hits; it does not write the user-facing sentence.

**Checks:**

- “expense ratio” plus “large cap” returns a `large-cap` chunk in the first position when that fact chunk exists.
- The returned URLs are all on the allowlist.
- Result length is at most 4.
- This function does not read `GROQ_API_KEY` and does not fetch HTTP URLs.

## Phase 7 — Generation

**Goal:** Turn retrieved chunks into a factual answer, and define the non-generation replies.

**Implement:** `generate/answer.py`.

**Factual path:**

1. Build a prompt that contains only the question and the retrieved chunk texts, each labeled with `chunk_id`, `title`, `url`, and `fetched_at`.
2. Instruct the model to use only that text, write at most three sentences, include exactly one markdown link whose href is one of the supplied chunk URLs, and add no return calculations and no buy/sell language.
3. Call Groq chat completions with `GROQ_MODEL`, temperature `0.1`, and a short max token limit (256).
4. Accept the draft only when all of these hold:
   - the body, excluding a trailing `Last updated` line if the model added one, has 1 to 3 sentences
   - there is exactly one markdown link
   - the href is one of the URLs in the retrieved chunks
5. Set `last_updated` from the `fetched_at` of the chunk whose URL was cited.
6. Set `kind` to `factual` and `path.chunk_ids` to the retrieved ids.

**Fallback:** If Groq errors, times out, or the draft fails the check, do not retry with a looser prompt. Return `kind: "fallback"` with: “The source page for {title} is linked below.” Use the top chunk’s title, URL, and `fetched_at`.

**Other kinds,** without calling Groq:

| Input | Result |
| --- | --- |
| `pii` | Fixed PII reply, `citation: null`, empty `chunk_ids` |
| `advice` | Fixed advice reply, educational link, empty `chunk_ids` |
| `performance` | Fixed performance reply. Choose the scheme from `mentioned_scheme` when present, otherwise from the top chunk. Citation is that page’s `factsheet_url`, or the page URL when the factsheet field is empty. |
| Weak retrieval | `not_found` reply, AMC overview citation and that page’s `fetched_at` |

**Checks:**

- A mocked Groq draft with two sentences and one allowlisted link is returned as `factual`.
- A mocked draft with a link outside the five URLs becomes `fallback`.
- A mocked draft with four sentences becomes `fallback`.
- Advice and PII branches do not call the Groq client. Test this by raising if the client is constructed.
- `GROQ_API_KEY` is read from the environment inside the Groq call only.

## Phase 8 — Chat API

**Goal:** One HTTP path that runs the question flow and stores nothing on the server.

**Implement:** `api/chat.py` with FastAPI. Serve it with `uvicorn api.chat:app --reload`.

**`POST /api/chat`**

Request: `{ "message": "<question>" }`. Reject an empty message with HTTP 400.

Order of work:

1. `classify(message)`.
2. On `pii` or `advice`, return the fixed reply. Do not log `message`. Do not call retrieval or Groq.
3. On `performance` or `factual`, call `retrieve_query`.
4. On `performance`, build the performance reply from the retrieved metadata.
5. On `factual`, if retrieval is weak, return `not_found`. Otherwise call generation.
6. Return the shared chat-response JSON.

Also:

- `GET /api/health` returns `{ "pages_indexed": <distinct page_id count> }`. It reads Chroma only. It does not embed.
- Mount `web/` as static files at `/` so phase 9 has a host. A missing `index.html` can be a placeholder until phase 9.
- Do not add a history endpoint, a database, or a write of the question to disk.

**Checks:**

- Health reports `pages_indexed: 5` after phase 4.
- `POST` with a PAN returns `kind: "pii"`, and the server log and any new file do not contain that PAN.
- `POST` “Should I sell?” returns `kind: "advice"` and the educational URL, with no Groq request. Point the Groq base URL at an unused local port during this test and confirm nothing connects.
- `POST` asking for a scheme’s expense ratio returns `kind: "factual"` or a legitimate `fallback`, with one corpus citation and a `last_updated` date.
- `POST` asking for 1-year returns returns `kind: "performance"` and does not contain a computed percentage invented by the model.

## Phase 9 — Chat UI

**Goal:** A single page a reviewer can use without reading the code.

**Implement:** `web/index.html`, `web/styles.css`, `web/app.js`. No frontend build step. The API serves these files.

**Layout:**

- Page column, centered, max width about 760px, white background, dark text, one green accent (`#00b386`) for the send button, links, and example chips.
- Header with the product name “HDFC Mutual Fund FAQ” and the line “Facts about HDFC schemes, from public Groww pages.”
- A persistent disclaimer under the header: **Facts-only. No investment advice.**
- Transcript region that grows above the input and scrolls.
- Input row fixed to the bottom of the column: text field and Send button. Enter sends. Shift+Enter inserts a newline.

**First view**, before any user message:

- Welcome: “Ask a factual question about these HDFC Mutual Fund schemes.”
- Three buttons that send these questions as normal chat messages:
  1. What is the expense ratio of HDFC Large Cap Fund Direct Growth?
  2. What is the lock-in period of HDFC ELSS Tax Saver Fund?
  3. What is the minimum SIP for HDFC Flexi Cap Direct Plan Growth?

**A user turn** renders the question as plain text.

**An assistant turn** renders:

- the `answer` text
- a source line when `citation` is present: the citation title as a link, opening in a new tab
- `Last updated from sources: <last_updated>` when `last_updated` is present
- a collapsed `<details>` labeled “Answer path” when `path.chunk_ids` is non-empty, listing `pages_indexed`, each chunk id, and `cited_url`

Do not render a returns chart, a comparison table, or star ratings.

**Client behavior:**

- `POST /api/chat` with the typed message.
- Disable Send while the request is in flight.
- On HTTP failure, show “The assistant could not answer just now.” Do not clear the question.
- Keep the transcript in memory only. Reloading the page clears it.
- If the user sends a message and the response is `pii`, still show the refusal, and do not keep the original message in the transcript. Show “Personal data was removed.” in its place.

**Checks, in the browser:**

- Opening `/` shows the welcome line, three examples, and the disclaimer without sending a request.
- Clicking an example shows a factual answer, one source link, the last-updated line, and a collapsed answer path.
- “Should I buy this fund?” shows the advice refusal and the Groww mutual-fund link, and no answer path.
- A message containing an email shows the PII refusal, and the typed email is not left in the transcript.
- Narrow viewport: the input stays usable and the transcript still scrolls above it.

## Done

The demo is complete when:

1. `python -m pipeline.load`, `chunk`, `embed`, and `retrieve` have been run in that order, and health reports five pages.
2. The UI answers an expense-ratio, lock-in, and minimum-SIP question with one corpus link and a last-updated line.
3. A buy/sell question returns the advice refusal and does not call Groq.
4. A returns question returns the factsheet or scheme link and no calculated return.
5. A personal-data message is refused and is absent from the page afterward.
6. `store/chroma` contains only URLs from `store/corpus.json`.
