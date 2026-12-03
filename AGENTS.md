# AGENTS.md

Course code repo for Udacity **CD13318 — Large Language Models and Text Generation**.
~24 Python exercise files, no build / test / lint tooling.

## Learning workflow
- The user edits the code files. Do not create or modify code on their behalf unless they explicitly
  ask the agent to make that particular change. The user may explicitly authorize edits to other
  files, such as this `AGENTS.md`, without authorizing code edits.
- Help the user understand and implement each change hands-on. Explain what the relevant function
  does, how the proposed change works, and how it fits into the exercise and the course concepts.
  Give concrete, appropriately sized implementation guidance or code examples when useful, and
  help the user verify and debug their own work. Adapt the level of detail to their questions.
- Read and review code, run appropriate non-mutating checks when authorized, and explain findings.
  Avoid silently completing exercise TODOs or replacing the user's learning with agent-written code.

## TODO convention
- TODO comments are intentionally kept in the exercise files as progress markers; do not delete them.
- A completed TODO is marked with Markdown strikethrough: `~~TODO: <description>~~`.

## Block comment convention
- Python has no block comment syntax. A visually delimited multi-line note is conventionally
  written as a triple-quoted string (a no-op expression statement); it is not a docstring. Do not flag this as an issue in any form of code review.

## Work in `starter/`, not `solution/`
- Exercises to edit live in `starter/`. Treat `solution/` as a reference — read it to check work,
  do not modify it.
- `solution/` is also indexed alongside `starter/`, so don't assume a file only exists in one place.

## ⚠️ Paths have spaces — often a trailing space
Two top-level directories **end with a trailing space** (verified):
`Implementing Tokens Embeddings and Vector Search ` and `Strategic Model Selection & Economics `.
- **Always quote paths** and never assume a path has no spaces. Copying a path from `ls`/`find`
  output silently drops the trailing space and breaks the command.
- `cd`/`ls` into these dirs with a quoted name or a glob.

## Layout
- One top-level folder per lesson (e.g. `Strategic Model Selection & Economics /`, `Implementing RAG with Vector Databases`).
- Each lesson has one+ exercises, each with `starter/` (skeleton with TODOs) and `solution/` (reference answer key).
- Every exercise ships its own `README.md` (objectives + setup + completion checklist). Root `README.md` is only the course title.

## NASA final project
- There is no provided solution. Use the documentation in
  `Project-NASA-Mission-Intelligence-Starter/docs/`, including `4-project-rubric.md`, to guide
  implementation and validate the project against the rubric.
- Other exercises can provide reference code. For example,
  `RAG Evaluation Implementation/exercises/starter/ragas_rag_evaluation.py` is a Ragas 0.4.x
  reference. Review its behavior and compatibility before adapting it.

## OpenAI and Vocareum

- Vocareum keys use its gateway and may have course-specific model restrictions. Respect the
  workspace's `OPENAI_API_KEY`; do not log keys. The gateway has rejected
  `/v1/models` in this course, so `models.list()` cannot be assumed to work. Confirm model IDs
  from the course or by a small authorized request, which may consume the course budget.
- Prefer `gpt-6-luna` for OpenAI language-model tasks. If there is a compelling reason to use a
  different model, discuss it with the user and obtain their confirmation or denial first.
  Do not assume the preferred model is enabled for the course key.
- As of 2026-12-01, Vocareum lists GPT-6.1 Sol, GPT-6 Astra, GPT-5.6 Sol, GPT-5.6 Terra,
  GPT-5.6 Luna, and GPT-5.5 for its Atlas app-building feature. These are candidates, not a
  complete gateway catalog or confirmation of Udacity key access. OpenAI lists `gpt-6-luna`
  and `text-embedding-3-small` in its catalog. Recheck model status and course access before use.
  Sources: [Vocareum Atlas](https://help.vocareum.com/en/articles/17158868-configuring-genai-access-for-atlas),
  [OpenAI model catalog](https://developers.openai.com/api/docs/models/all), and
  [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations).

## Setup & running
- Python 3.14 locally. No shared `requirements.txt` — the NASA project is the exception
  (`Project-NASA-Mission-Intelligence-Starter/requirements.txt`).
- Exercises call the OpenAI SDK. Set the key or API calls fail:
  `export OPENAI_API_KEY=...` — stored in root `.env` (gitignored; course keys are Vocareum `voc-...`).
- Install deps per exercise (common: `openai pandas matplotlib seaborn numpy`), then run the script directly:
  `python3 <path>/file.py`
- No tests / CI. Syntax-check before running: `python3 -m py_compile <path>/file.py`.

## Ragas 0.4.x
- Before changing Ragas code, check the installed version in the same Python environment that runs
  the exercise, for example `python -c "import sys, ragas; print(sys.executable, ragas.__version__)"`.
  Udacity workspaces and local environments may have different versions. Verify version-specific
  behavior against the installed source or the matching Ragas release tag before making claims.

### API compatibility

- Ragas 0.4.3 and 0.4.4 have legacy and collections metric APIs. In 0.4.4,
  `ragas.metrics` exports legacy metric classes with deprecation warnings. Modern classes are
  exported from `ragas.metrics.collections`. Check the installed version's exports and constructor
  signatures for each metric; do not pass `embeddings` to every metric indiscriminately.
- In 0.4.4, `evaluate()` expects legacy metric instances. Collections metrics use `score()` or
  `ascore()` and have their own input signatures. Do not mix the APIs by passing collections
  metrics to `evaluate()`. Migrate the scoring workflow as well as the imports.

### Client compatibility

- Client compatibility depends on the metric and version. In 0.4.3, collections metrics such as
  `Faithfulness` and `AnswerRelevancy` call `llm.agenerate()`, which rejects a synchronous OpenAI
  client returned through `llm_factory()`. `AnswerRelevancy` also calls async embedding methods,
  which reject a synchronous OpenAI client. Its `score()` runs `ascore()`, so it follows the same
  path. Use `AsyncOpenAI` for both the LLM and OpenAI embeddings for this workflow.
- In 0.4.4, `llm_factory()`'s `agenerate()` supports a synchronous client via a worker thread,
  but the modern OpenAI embedding provider's async methods still reject a synchronous client.
  Using `AsyncOpenAI` for both components supports the collections `AnswerRelevancy` path.
- In 0.4.4 the legacy `ContextRelevance` calls `agenerate_text()`, which the LLM returned by
  `llm_factory()` does not provide. It may return `NaN` after catching the error. The collections
  `ContextRelevance` uses the modern LLM interface. For a legacy `evaluate()` workflow, pass
  compatible LangChain LLM and embedding objects through `evaluate()`'s `llm` and `embeddings`
  parameters so Ragas can wrap them. Check scores and logs for failures.

### Embedding factory

- The 0.4.4 `ragas.embeddings.embedding_factory` wrapper warns when called. Modern code may use
  `OpenAIEmbeddings` from `ragas.embeddings`, or the factory from `ragas.embeddings.base`.
  Choose the client and interface required by the selected metric and scoring path.

### Versioned references

- Versioned references: [0.4.3 LLM](https://github.com/vibrantlabsai/ragas/blob/v0.4.3/src/ragas/llms/base.py),
  [0.4.3 AnswerRelevancy](https://github.com/vibrantlabsai/ragas/blob/v0.4.3/src/ragas/metrics/collections/answer_relevancy/metric.py),
  [0.4.4 evaluation](https://github.com/vibrantlabsai/ragas/blob/v0.4.4/src/ragas/evaluation.py),
  [0.4.4 embeddings](https://github.com/vibrantlabsai/ragas/blob/v0.4.4/src/ragas/embeddings/openai_provider.py),
  and [0.4.4 release notes](https://github.com/vibrantlabsai/ragas/releases/tag/v0.4.4).

## Code retrieval and tooling
- Read code through Serena and/or CodeGraph first. Use direct file reads or text search for code only
  as a last resort when these tools are unavailable, fail, or cannot provide the needed content.
  Explain the limitation when using a fallback. Non-code files such as `AGENTS.md` and exercise
  README files can be read directly.
- Use CodeGraph first when its index is available to locate unfamiliar code, trace call paths or
  dependencies, understand cross-file behavior, or assess impact. Start with `codegraph_explore`,
  naming relevant files or symbols. Its results include source code; do not reread source already
  returned unless needed to resolve an omission, stale index, or other uncertainty. Do not create
  an index without the user's request.
- Use Serena for focused, language-server-backed work: start with a file's symbol overview when
  exploring an unfamiliar file, retrieve a specific function or class body with `find_symbol`,
  and find callers with `find_referencing_symbols`. Use its pattern search for code when a symbol
  is unknown or the needed content lies outside symbols. Read Serena's instructions and activate
  the project before using it. Apply the learning workflow above to all editing tools.
- `.serena/` is configured for Python. Scope Serena lookups with `relative_path` to the relevant
  exercise, normally its `starter/` directory. The root `.codegraph/` index includes both
  `starter/` and `solution/`; check paths and filter to the intended exercise and directory.
