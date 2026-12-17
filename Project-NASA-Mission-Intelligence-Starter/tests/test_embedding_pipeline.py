""" Unit tests for embedding_pipeline.py - fully offline (no network, no budget)
    + some integration testing with ChromaDB

# Strategy:
- Each test builds a pipeline against a throwaway ChromaDB in tmp_path with a
  dummy API key (Chroma is real but isolated; the key is never used).
- All embedding API calls are swappedfor a deterministic fake, so no
  Vocareum / OpenAI requests are ever made.
- Chunking tests use digits-only text so sentence-boundary adjustment never
  kicks in and chunk offsets are exactly predictable.
- Async tests use @pytest.mark.asyncio (pytest-asyncio is installed).
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from constants import (
    DOC_MAX_LEN,
    KEY_COLLECTION_NAME,
    KEY_DOCUMENT_COUNT,
    KEY_MISSION,
    KEY_SOURCE,
    MISSION_APOLLO_11,
    MISSION_APOLLO_13,
    MISSION_APOLLO11,
    MISSION_APOLLO13,
    MISSION_CHALLENGER,
)
from embedding_pipeline import (
    ChromaEmbeddingPipelineTextOnly,
    _DEFAULT_BATCH_SIZE,
    _DOC_OVERLAP_LEN,
    _EMBED_CONCURRENCY,
    _KEY_CHUNK_INDEX,
    _STAT_ADDED,
    _STAT_DOCS_ADDED,
    _STAT_DOCS_SKIPPED,
    _STAT_DOCS_UPDATED,
    _STAT_ERRORS,
    _STAT_FILES_PROCESSED,
    _STAT_MISSION_ADDED,
    _STAT_MISSION_CHUNKS,
    _STAT_MISSION_FILES,
    _STAT_MISSION_SKIPPED,
    _STAT_MISSION_UPDATED,
    _STAT_MISSIONS,
    _STAT_SKIPPED,
    _STAT_TOTAL_CHUNKS,
    _STAT_UPDATED,
    _UPDATE_MODE_REPLACE,
    _UPDATE_MODE_SKIP,
    _UPDATE_MODE_UPDATE,
)

_SOURCE_DOC = "doc.txt"

_STRING_BADMARKER = "BADMARKER"
_STRING_HELLO_WORLD = "hello world"
_STRING_0123456789 = "0123456789"


# Helpers

@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """Pipeline on a throwaway ChromaDB; dummy key (never used for requests)."""
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    return ChromaEmbeddingPipelineTextOnly(
        openai_api_key="voc-test-key",
        chroma_persist_directory=str(tmp_path / "chroma"),
        collection_name="test_collection",
    )


def _fake_embeddings(pipeline):
    """Swap the embedding API call for a deterministic offline fake.

    Returns the list of recorded calls; each entry is (model, [texts]).
    Embedding vector for a text is [len(text)] so order is assertable.
    """
    calls = []

    async def fake_create(*, model, input, **kwargs):
        calls.append((model, list(input)))
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[float(len(t))]) for t in input]
        )

    pipeline.client.embeddings.create = fake_create

    return calls


def _make_docs(n=3):
    """Deterministic (text, metadata) pairs with unique chunk indices."""
    return [
        (f"chunk number {i} of the document", {_KEY_CHUNK_INDEX: i, KEY_MISSION: MISSION_APOLLO11, KEY_SOURCE: _SOURCE_DOC},)
        for i in range(n)
    ]


# Test chunk_text

def test_chunk_text_empty_returns_empty_list(pipeline):
    assert pipeline.chunk_text("   ", {}) == []


def test_chunk_text_short_text_single_chunk(pipeline):
    result = pipeline.chunk_text(_STRING_HELLO_WORLD, {KEY_MISSION: MISSION_APOLLO_11})
    assert len(result) == 1
    text, meta = result[0]
    assert text == _STRING_HELLO_WORLD
    assert meta[_KEY_CHUNK_INDEX] == 0
    assert meta[KEY_MISSION] == MISSION_APOLLO_11


def test_chunk_text_exact_chunk_size_is_one_chunk(pipeline):
    text = _STRING_0123456789 * (DOC_MAX_LEN // 10) # exactly DOC_MAX_LEN chars
    result = pipeline.chunk_text(text, {})
    assert len(result) == 1
    assert len(result[0][0]) == DOC_MAX_LEN


def test_chunk_text_overlap_and_chunk_indices(pipeline):
    text = _STRING_0123456789 * 250 # 2500 chars, no separators -> pure stride
    stride = DOC_MAX_LEN - _DOC_OVERLAP_LEN
    result = pipeline.chunk_text(text, {})
    chunks = [c[0] for c in result]
    assert [m[_KEY_CHUNK_INDEX] for _, m in result] == [0, 1, 2]
    assert chunks[0] == text[:DOC_MAX_LEN]
    assert chunks[1] == text[stride:stride + DOC_MAX_LEN]
    assert chunks[2] == text[2 * stride:]

    # next chunk begins with DOC_OVERLAP_LEN chars before the previous ends
    # that is, the _DOC_OVERLAP_LEN end of one chunk is the start of the next one
    assert chunks[1][:_DOC_OVERLAP_LEN] == chunks[0][-_DOC_OVERLAP_LEN:]


def test_chunk_text_long_text_robust_checks(pipeline):
    text = " ".join(f"Sentence {i} about the mission." for i in range(120))
    stripped = text.strip()
    result = pipeline.chunk_text(text, {})
    assert len(result) > 1
    assert [m[_KEY_CHUNK_INDEX] for _, m in result] == list(range(len(result)))
    for chunk, _ in result:
        assert 0 < len(chunk) <= DOC_MAX_LEN
    assert stripped.endswith(result[-1][0]) # covers last chunk ends at EOF


# Test generate_document_id()

def test_generate_document_id_stable_and_unique(pipeline):
    file_path = Path(f"data/{MISSION_APOLLO11}/{_SOURCE_DOC}")
    meta = {_KEY_CHUNK_INDEX: 2, KEY_MISSION: MISSION_APOLLO_11, KEY_SOURCE: _SOURCE_DOC}
    doc_id = pipeline.generate_document_id(file_path, meta)
    assert doc_id == pipeline.generate_document_id(file_path, meta) # assert stability
    assert MISSION_APOLLO_11 in doc_id and _SOURCE_DOC in doc_id and "chunk" in doc_id
    other_meta = dict(meta, **{_KEY_CHUNK_INDEX: 3})
    assert pipeline.generate_document_id(file_path, other_meta) != doc_id

    assert MISSION_CHALLENGER in pipeline.generate_document_id(
        file_path, 
        {
            _KEY_CHUNK_INDEX: 0,
            KEY_MISSION: MISSION_CHALLENGER,
            KEY_SOURCE: "s"
        }
    )
    assert MISSION_APOLLO_11 in pipeline.generate_document_id(file_path, {_KEY_CHUNK_INDEX: 0})


# Test embed_texts() - async core

@pytest.mark.asyncio
async def test_embed_texts_empty_list(pipeline):
    calls = _fake_embeddings(pipeline)
    assert await pipeline.embed_texts([]) == []
    assert calls == [] # no API calls at all?


@pytest.mark.asyncio
async def test_embed_texts_batches_preserve_order(pipeline):
    calls = _fake_embeddings(pipeline)
    result = await pipeline.embed_texts(["a", "bb", "ccc", "dddd"], batch_size=2)
    assert [c[1] for c in calls] == [["a", "bb"], ["ccc", "dddd"]]
    assert {c[0] for c in calls} == {pipeline.embedding_model}
    assert result == [[1.0], [2.0], [3.0], [4.0]] # order matches input


@pytest.mark.asyncio
async def test_embed_texts_default_batch_size(pipeline):
    calls = _fake_embeddings(pipeline)
    await pipeline.embed_texts([f"t{i}" for i in range(_DEFAULT_BATCH_SIZE + 5)])
    assert [len(c[1]) for c in calls] == [_DEFAULT_BATCH_SIZE, 5]


@pytest.mark.asyncio
async def test_embed_texts_respects_concurrency_limit(pipeline):
    active = 0
    peak = 0

    async def _slow_create(*, model, input, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.05)
        active -= 1
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.0]) for _ in input])

    pipeline.client.embeddings.create = _slow_create
    result = await pipeline.embed_texts([f"{i}" for i in range(8)], batch_size=1)
    assert len(result) == 8
    assert peak <= _EMBED_CONCURRENCY # semaphore caps in-flight requests
    assert peak >= 2                  # batches genuinely overlapped 


# Test add_documents_to_collection() - real Chroma, fake embeddings

@pytest.mark.asyncio
async def test_add_documents_skip_mode_is_idempotent(pipeline):
    _fake_embeddings(pipeline)
    file_path = Path(f"data/{MISSION_APOLLO11}/{_SOURCE_DOC}")
    docs = _make_docs(3)
    stats1 = await pipeline.add_documents_to_collection(docs, file_path, _UPDATE_MODE_SKIP)
    assert (stats1[_STAT_ADDED], stats1[_STAT_UPDATED], stats1[_STAT_SKIPPED]) == (3, 0, 0)
    stats2 = await pipeline.add_documents_to_collection(docs, file_path, _UPDATE_MODE_SKIP)
    assert (stats2[_STAT_ADDED], stats2[_STAT_UPDATED], stats2[_STAT_SKIPPED]) == (0, 0, 3)
    assert pipeline.collection.count() == 3


@pytest.mark.asyncio
async def test_add_documents_update_mode(pipeline):
    calls = _fake_embeddings(pipeline)
    file_path = Path(f"data/{MISSION_APOLLO13}/{_SOURCE_DOC}")
    docs = _make_docs(3)
    await pipeline.add_documents_to_collection(docs, file_path, _UPDATE_MODE_SKIP)
    calls.clear()
    stats = await pipeline.add_documents_to_collection(docs, file_path, _UPDATE_MODE_UPDATE)
    assert (stats[_STAT_ADDED], stats[_STAT_UPDATED], stats[_STAT_SKIPPED]) == (0, 3, 0)
    assert [len(c[1]) for c in calls] == [3] # updated set embedded in one batch
    assert pipeline.collection.count() == 3


@pytest.mark.asyncio
async def test_add_documents_replace_mode(pipeline):
    _fake_embeddings(pipeline) # just need the call to install the fake; no assignment needed
    file_path = Path(f"data/{MISSION_CHALLENGER}/{_SOURCE_DOC}")
    docs = _make_docs(3)
    await pipeline.add_documents_to_collection(docs, file_path, _UPDATE_MODE_SKIP)
    stats = await pipeline.add_documents_to_collection(docs, file_path, _UPDATE_MODE_REPLACE)
    assert (stats[_STAT_ADDED], stats[_STAT_UPDATED], stats[_STAT_SKIPPED]) == (3, 0, 0)
    assert pipeline.collection.count() == 3 # deleted, then re-added


@pytest.mark.asyncio
async def test_add_documents_empty_returns_zero_stats(pipeline):
    calls = _fake_embeddings(pipeline)
    stats = await pipeline.add_documents_to_collection([], Path(f"data/{MISSION_APOLLO11}/{_SOURCE_DOC}"))
    assert stats == {_STAT_ADDED: 0, _STAT_UPDATED: 0, _STAT_SKIPPED: 0}
    assert calls == []


# Test process_all_text_data() + get_collection_info()

@pytest.mark.asyncio
async def test_process_all_text_data_aggregates_stats(pipeline, tmp_path):
    calls = _fake_embeddings(pipeline)
    content = _STRING_0123456789 * 250 # 2,500 chars -> exactly 3 chunks per file
    base = tmp_path / "data"
    for mission_dir in (MISSION_APOLLO11, MISSION_APOLLO13, MISSION_CHALLENGER):
        d = base / mission_dir
        d.mkdir(parents=True)
        (d / _SOURCE_DOC).write_text(content)

    stats = await pipeline.process_all_text_data(str(base))

    assert stats[_STAT_FILES_PROCESSED] == 3
    assert stats[_STAT_DOCS_ADDED] == 9
    assert stats[_STAT_TOTAL_CHUNKS] == 9
    assert stats[_STAT_DOCS_UPDATED] == 0
    assert stats[_STAT_DOCS_SKIPPED] == 0
    assert stats[_STAT_ERRORS] == 0
    assert len(calls) == 3 # one embedding call per file

    missions = stats[_STAT_MISSIONS]
    assert set(missions) == {MISSION_APOLLO_11, MISSION_APOLLO_13, MISSION_CHALLENGER}
    for mission_stats in missions.values():
        assert mission_stats[_STAT_MISSION_FILES] == 1
        assert mission_stats[_STAT_MISSION_CHUNKS] == 3
        assert mission_stats[_STAT_MISSION_ADDED] == 3
        assert mission_stats[_STAT_MISSION_UPDATED] == 0
        assert mission_stats[_STAT_MISSION_SKIPPED] == 0
        assert pipeline.collection.count() == 9


@pytest.mark.asyncio
async def test_get_collection_info_counts(pipeline):
    _fake_embeddings(pipeline)
    info = pipeline.get_collection_info()
    assert info[KEY_COLLECTION_NAME] == pipeline.collection_name
    assert info[KEY_DOCUMENT_COUNT] == 0
    await pipeline.add_documents_to_collection(_make_docs(2), Path(f"data/{MISSION_APOLLO11}/{_SOURCE_DOC}"))
    assert pipeline.get_collection_info()[KEY_DOCUMENT_COUNT] == 2


# Edge cases (empty files, network errors, invalid inputs)

def test_process_text_file_empty_file_returns_empty(pipeline, tmp_path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n  ")
    assert pipeline.process_text_file(empty_file) == []


def test_process_text_file_missing_file_returns_empty(pipeline):
    assert pipeline.process_text_file(Path("data/does_not_exist.txt")) == []


@pytest.mark.asyncio
async def test_process_all_text_data_api_error_counted_and_others_continue(pipeline, tmp_path):
    async def flaky_create(*, model, input, **kwargs):
        if any(t.startswith(_STRING_BADMARKER) for t in input):
            raise RuntimeError("simulated API failure")

        return SimpleNamespace(data=[SimpleNamespace(embedding=[float(len(t))]) for t in input])

    pipeline.client.embeddings.create = flaky_create

    base = tmp_path / "data"
    for mission_dir in (MISSION_APOLLO11, MISSION_APOLLO13, MISSION_CHALLENGER):
        (base / mission_dir).mkdir(parents=True)

    (base / MISSION_APOLLO11 / _SOURCE_DOC).write_text(_STRING_0123456789 * 250) # healthy, 3 chunks
    (base / MISSION_APOLLO13 / _SOURCE_DOC).write_text(f"{_STRING_BADMARKER} {'x' * 2492}") # triggers the failure
    (base / MISSION_CHALLENGER / _SOURCE_DOC).write_text(_STRING_0123456789 * 250) # healthy, 3 chunks

    stats = await pipeline.process_all_text_data(str(base))

    assert stats[_STAT_ERRORS] == 1 # failed file counted
    assert stats[_STAT_FILES_PROCESSED] == 2 # the run did not abort
    assert stats[_STAT_DOCS_ADDED] == 6 # 3 + 3 from the healthy files
    assert set(stats[_STAT_MISSIONS]) == {MISSION_APOLLO_11, MISSION_CHALLENGER} # no Apollo 13 entry