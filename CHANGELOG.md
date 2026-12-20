# Changelog

All notable changes to `llama-index-selectors-nace`, `llama-index-evaluation-nace`,
`llama-index-readers-nace` and `llama-index-postprocessor-nace` are listed here. The selectors and
evaluation packages are released together with the same version number; the reader and
postprocessor packages each have their own.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the packages follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [postprocessor 0.1.0] - 2026-12-19

### Added

- New package `llama-index-postprocessor-nace` with `NaceRerank`, a node postprocessor that reranks
  retrieved nodes by Drex's probability that each passage helps answer the query. Every node is one
  yes/no question; a request holds up to 512 passages and 600,000 bytes of questions, and longer
  lists are split in order (a single larger passage goes alone, untruncated). `apostprocess_nodes`
  keeps at most 8 requests in flight and stops at the first failure. `top_n` keeps the best nodes
  and `min_probability` drops the rest by probability; the returned nodes carry the probability as
  their score. Each passage gets its own probability of helping answer the query, so a threshold
  can keep five passages, one, or none. The other passages in the request and their order can shift
  a score slightly, so choose the threshold on representative queries and pin the model (for
  example `drex-max-v2`) if you rely on it. `model`, `base_url` and `timeout` are fields, so
  `to_dict()` / `from_dict()` round-trip them (never the API key); `top_n` and `min_probability`
  are validated on assignment too. Reports rerank events to LlamaIndex instrumentation and
  callbacks. Within 0.015 nDCG@10 of `LLMRerank` on Claude Sonnet 5.5 on SciFact and FiQA at 73-84x
  lower cost (`benchmark/README.md`).

## [0.3.0] - 2026-12-19

### Changed

- `llama-index-selectors-nace` and `llama-index-evaluation-nace` default to `drex-latest`, Drex's
  alias for its newest model (`drex-max-v2` today), so the default follows Drex releases without a
  package release. The previous default, `drex-max-v1.2`, was retired by Nace on 2026-12-19 and is
  answered by `drex-max-v2`, so default requests return the same model as before. Pin
  `model="drex-max-v2"` if you need results that never change; an explicit `model=` (retired ids
  included) is still sent as given.
- The OpenRouter default is `nace-ai/drex-max-v2`. It was `nace-ai/drex-max`, which OpenRouter
  stopped serving on 2026-12-19.
- Images are no longer refused for `drex-v2.0` and `drex-v1.5`. Both ids are retired, and Drex
  answers them with `drex-max-v2`, which reads images. `NaceImageModelError` stays for any
  text-only model Drex ships later. `drex-max-v2` takes up to 8 images per request, like the retired
  Drex Max ids; the image limit for `drex-latest` is left to Drex.
- The live tests use `drex-latest` and `drex-max-v2`. The benchmark results are unchanged and were
  measured on `drex-max-v1.1` and `drex-v2.0`; the READMEs now say so.

## [readers 0.2.2] - 2026-12-19

### Changed

- Ships the shared `_drex/` client with the `drex-latest` default (see 0.3.0). `NaceReader` itself
  is unchanged.

## [readers 0.2.1] - 2026-12-19

No change to the package's code; the version moves so PyPI shows the new description and keywords.

### Changed

- The PyPI description reads "LlamaIndex reader: scanned PDFs and Office files to Markdown with
  OCR, tables and page numbers".
- The package has PyPI keywords: `llama-index-reader`, `document-loader`, `pdf-to-markdown`,
  `ocr`, `scanned-pdf`, `table-extraction`, `rag` and others.

## [readers 0.2.0] - 2026-12-09

### Changed

- `NaceReader` asks NDI for Markdown tables (`output.table_format: "markdown"`), so a table in
  the Markdown is a pipe table instead of an HTML `<table>` (NDI's own default). The new
  `table_format` argument (`"markdown"` or `"html"`) chooses; `output.table_format` in
  `parse_options` is refused in favour of it. These are the settings the Open WebUI adapter uses;
  the README quick start chunks by page (`chunking_strategy="page"`).

## [0.2.0] - 2026-12-09

### Changed

- `llama-index-selectors-nace` and `llama-index-evaluation-nace` default to `drex-max-v1.2`. The
  previous default, `drex-max-v1.1`, was retired by Nace on 2026-11-25 and is answered by
  `drex-max-v1.2`, so default requests return the same model as before; they now name it. Image
  requests on a text-only `NACE_DEFAULT_DECISION_MODEL` also go to `drex-max-v1.2`, which takes up
  to 8 images per request. An explicit `model="drex-max-v1.1"` is still sent as given. The
  OpenRouter default stays `nace-ai/drex-max`.

## [readers 0.1.1] - 2026-12-09

### Changed

- Ships the shared `_drex/` client with the `drex-max-v1.2` default (see 0.2.0). `NaceReader`
  itself is unchanged.

## [readers 0.1.0] - 2026-11-20

### Added

- `llama-index-readers-nace` 0.1.0: `NaceReader`, a LlamaIndex reader that parses files into
  `Document` objects with NDI (Nace Document Intelligence).

### Fixed

- Waiting for a parse job and downloading the full text of a truncated result are bounded by
  `job_timeout`: every poll's HTTP timeout is capped (at most 95 s, or the remaining budget if smaller)
  and its retry waits (a `Retry-After` header included) are bounded by the time left, a
  stalled download transfer ends on a finite read timeout instead of hanging, and a result
  that arrives after the budget is normally refused. The bound is best-effort: a request already
  in flight, an SDK retry or the cleanup can run slightly past the deadline.
- The job and file deletions of a cleanup share a short fixed budget (10 s, and a file
  deletion can be held up to 25 s longer while the SDK waits for Nace to confirm the
  erasure): a long `Retry-After` on a deletion is refused with a warning instead of being
  slept, a retry can still reuse the first request's timeout, and a spent budget skips the remaining deletions with a warning.
- A server that echoes the configured API key back in an error response never has it reach an
  error message, the stored `body` or `issues`, or a failed job's error.
- With `chunking_strategy` set, a malformed `chunks` value in a result raises a validation
  error instead of silently returning one document with the whole text.

## [0.1.2] - 2026-10-30

### Security

- A custom `base_url=` without `api_key=` is refused instead of receiving `NACE_API_KEY`.
- OpenRouter mode (`openrouter=True`, or an `openrouter.ai` host) never uses `NACE_API_KEY`; it uses `api_key=` or `OPENROUTER_API_KEY`.
- The ambient `OPENROUTER_API_KEY` is used only for `https://openrouter.ai` on port 443.
- Internal deployment headers and the matching cookie are sent only to `https://console.nace.ai` and `https://drex.nace.ai`, and removed from requests to other hosts.
- Redirects to another origin, including port 0 and a different IPv6 zone id, are refused before the request is sent, including on a caller-supplied HTTP client.
- The redirect guard applies to this integration's requests only, so other SDK traffic on a shared HTTP client is left alone.
- Base URLs are validated: http(s) only, a host, no credentials, query or fragment, a valid port other than 0.
- Hosts are checked as httpx will connect to them, so Unicode dots or other IDNA forms can't disguise an OpenRouter or Nace host.
- Response-controlled keys and the SDK's validation text no longer appear in error messages.
- These protections hold on every supported `nace-sdk` version (0.3.0 and later).

### Fixed

- Out-of-range or non-finite probabilities and scores raise `NaceAPIResponseValidationError`; a `NaN` could previously pass `min_confidence`.
- `default_index` is validated against the tools; an out-of-range value crashed `RouterQueryEngine`.
- Evaluator `threshold` and `score_threshold` are validated.
- A missing or wrong-type answer raises `NaceAPIResponseValidationError` instead of a bare `NaceError`.
- Error messages are capped at 500 characters, keeping the billing link and request id.
- An OpenRouter 402 points to OpenRouter credits instead of Nace billing.
- A string in `image_urls=` or `ImageNode.image_url` never reads a local file; use `image_paths` for files.

### Added

- Every Drex error class, including `NaceRedirectError`, is exported from both packages, and a `client=` from the other package is refused.
- `close()` and `aclose()` on selectors and evaluators release the HTTP connections they opened.

### Changed

- `openrouter.ai` is matched exactly; use `openrouter=True` for other OpenRouter-format hosts.
- The legacy `DREX_BASE_URL` is resolved by the integration, so OpenRouter detection and the key rules apply to it.
- CI tests both packages on the lowest and newest supported dependencies, and the release workflow runs the tests before publishing.

## [0.1.1] - 2026-10-29

### Added

- PyPI install instructions in both package READMEs.

## [0.1.0] - 2026-10-29

First release.

[Unreleased]: https://github.com/nace-ai/llama-index-nace/compare/selectors-v0.3.0...HEAD
[0.3.0]: https://github.com/nace-ai/llama-index-nace/compare/selectors-v0.2.0...selectors-v0.3.0
[0.2.0]: https://github.com/nace-ai/llama-index-nace/compare/selectors-v0.1.2...selectors-v0.2.0
[0.1.2]: https://github.com/nace-ai/llama-index-nace/compare/selectors-v0.1.1...selectors-v0.1.2
[0.1.1]: https://github.com/nace-ai/llama-index-nace/compare/selectors-v0.1.0...selectors-v0.1.1
[0.1.0]: https://github.com/nace-ai/llama-index-nace/releases/tag/selectors-v0.1.0
