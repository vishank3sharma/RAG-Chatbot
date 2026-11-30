# PRD: HDFC Mutual Fund FAQ Assistant

**Product:** Facts-only FAQ assistant for HDFC Mutual Fund schemes, sourced from Groww public pages  
**Source app:** [Groww](https://groww.in/)  
**AMC:** HDFC Mutual Fund  
**Type:** Demo prototype  
**Status:** Draft

## 1. Summary

Build a small FAQ assistant that answers factual questions about selected HDFC Mutual Fund schemes. Answers come only from a fixed set of official public Groww pages. Every answer includes one source link. The assistant does not give investment advice.

Typical facts it can answer: expense ratio, exit load, minimum SIP, lock-in (ELSS), riskometer, benchmark, and how to download statements.

## 2. Problem

Retail users and support or content teams repeat the same scheme-level questions. Those answers already exist on public scheme pages, but they are spread across pages and easy to misstate. A facts-only assistant should retrieve the answer from the approved pages and show where it came from.

## 3. Who this helps

| User | Need |
| --- | --- |
| Retail users comparing schemes | A short factual answer with a link back to the official page |
| Support and content teams | Consistent replies to repetitive mutual-fund questions |

## 4. Goals

- Answer factual scheme questions from the approved corpus only.
- Attach one clear citation link to every answer.
- Refuse opinionated or portfolio questions with a polite, facts-only message and a relevant educational link.
- Show a professional chat UI in the style Groww could ship: conversation above, input at the bottom.
- Make each RAG stage explicit and implemented as its own phase: Loading, Chunking, Embedding, Retrieval.

## 5. Non-goals

- Investment advice, buy/sell recommendations, or portfolio construction.
- Computing, ranking, or comparing returns or other performance claims.
- Scraping any page other than the five URLs in the corpus.
- Using screenshots of app back-ends or third-party blogs as sources.
- Collecting or storing personal data.
- A production Groww integration, accounts, or live trading.

## 6. Corpus

Scope is one AMC (HDFC Mutual Fund) and these schemes. Load only these pages. Do not follow or scrape internal links.

| # | Page | URL |
| --- | --- | --- |
| 1 | AMC overview — HDFC Mutual Fund | https://groww.in/mutual-funds/amc/hdfc-mutual-funds |
| 2 | Large Cap — HDFC Large Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth |
| 3 | Flexi Cap — HDFC Flexi Cap Direct Plan Growth | https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth |
| 4 | ELSS — HDFC ELSS Tax Saver Fund Direct Plan Growth | https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth |
| 5 | Mid Cap — HDFC Mid Cap Fund Direct Growth | https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth |

## 7. Functional requirements

### 7.1 Questions in scope

The assistant answers factual queries, including:

- Expense ratio of a named scheme
- ELSS lock-in
- Minimum SIP
- Exit load
- Riskometer and benchmark
- How to download a capital-gains statement

If the user asks about performance or returns, do not compute or compare them. Link to the official factsheet instead.

### 7.2 Answer format

- Facts only.
- At most three sentences.
- Exactly one clear citation link, pointing at the corpus page the fact came from.
- End with a freshness line: `Last updated from sources: <date>`.

### 7.3 Refusals

For opinionated or portfolio questions (for example, “Should I buy?” or “Should I sell?”):

- Do not recommend an action.
- Reply with a short, polite, facts-only message.
- Include one relevant educational link.

### 7.4 Personal data

Do not accept or store PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers. If a user submits any of these, refuse to process them and do not persist the message content that contains them.

## 8. User experience

The layout follows a chat product (Claude / ChatGPT style): prior messages on top, question input fixed at the bottom.

The first screen includes:

- A welcome line
- Three example questions the user can send
- A visible disclaimer: **Facts-only. No investment advice.**

The same disclaimer stays available while chatting. Visual design should look like a professional surface Groww could use: clear type, restrained color, readable answers, and an obvious source link on each reply.

## 9. Constraints

- **Public sources only.** No app back-end screenshots. No third-party blogs as sources.
- **Closed corpus.** Only the five URLs in section 6. Do not crawl outbound or in-page links.
- **No PII.** Do not accept or store PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers.
- **No performance claims.** Do not compute or compare returns. If asked, link to the official factsheet.
- **Clarity.** Answers stay within three sentences and include `Last updated from sources:`.

## 10. Architecture

This is a demo. Each RAG stage is a separate implementation phase, and the product should make the stage visible (in code structure and, where useful, in the UI or logs).

| Phase | Stage | Requirement |
| --- | --- | --- |
| 1 | Loading | Ingest only the five corpus URLs |
| 2 | Chunking | Split loaded pages into chunks. Chunking strategy is chosen during implementation |
| 3 | Embedding | Embed chunks with `all-MiniLM-L6-v2` |
| 4 | Retrieval | Store and search vectors in ChromaDB, then pass retrieved context to the LLM |

**LLM:** Groq (`https://console.groq.com/keys`), model `qwen/qwen3.8-27b`.

Generation sits after retrieval. It must stay inside the retrieved context, attach one citation, and follow the refusal and length rules above.

## 11. Acceptance criteria

1. A user can open the app, read the welcome line, the three examples, and the facts-only disclaimer.
2. Asking for expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, or benchmark on a corpus scheme returns an answer of at most three sentences, one source link from the corpus, and `Last updated from sources:`.
3. Asking how to download a capital-gains statement returns a factual answer with one citation.
4. Asking whether to buy or sell returns a refusal plus one educational link, and no recommendation.
5. Asking for returns or performance does not produce a calculated or comparative return. The reply points at the official factsheet.
6. Submitting PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers is rejected and not stored.
7. The index contains only the five listed pages.
8. Loading, chunking, embedding, and retrieval exist as distinct phases, using `all-MiniLM-L6-v2` and ChromaDB.

## 12. Open implementation choices

- Chunk size, overlap, and splitting rules (chosen in the Chunking phase).
- Exact educational URL used on refusals, as long as it stays relevant and public.
- How “last updated” is recorded (page fetch date versus index build date), as long as the answer shows it.
