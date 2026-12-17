"""Unit tests for rag_client.py.

Run from the project root (the directory containing rag_client.py) with

    # Just the tests
    pytest tests/test_rag_client.py -v

    # With statement and branch coverage report:
    pytest tests/test_rag_client.py -v --cov=rag_client --cov-report=term-missing --cov-branch

The network is never used in these tests, so they can be run offline.
No real ChromaDB backend or OpenAI call is made: rag_client.Path, chromadb.PersistentClient,
OpenAIEmbeddingFunction and Settings are all patched, and the collection passed to
retrieve_documents()/format_context() is a small fake.
"""

from unittest import mock

import pytest

from constants import (
    DEFAULT_EMBEDDING_MODEL,
    DOC_MAX_LEN,
    KEY_COLLECTION_NAME,
    KEY_DOCUMENT_COUNT,
    KEY_DOCUMENTS,
    KEY_MISSION,
    KEY_SOURCE,
)
import rag_client
from rag_client import (
    _KEY_DIRECTORY,
    _KEY_DISPLAY_NAME,
    _KEY_DOCUMENT_CATEGORY,
    _KEY_EQ,
    _STRING_ELLIPSIS,
    _STRING_GENERAL,
    _STRING_UNKNOWN,
    _STRING_UNKNOWN_SOURCE,
)

# Helpers

_KEY_API_KEY = "api_key"
_KEY_METADATAS = "metadatas"
_KEY_MODEL_NAME = "model_name"
_KEY_N_RESULTS = "n_results"
_KEY_QUERY_TEXTS = "query_texts"
_KEY_WHERE = "where"

_MOCK_RESPONSE = {KEY_DOCUMENTS: [["doc-one", "doc-two"]], _KEY_METADATAS: [[{}, {}]]}

def _fake_collection(query_error=None, response=None):
    """A fake Collection whose query() returns a controlled response (or raises an Exception)"""
    coll = mock.MagicMock()
    if query_error:
        coll.query.side_effect = query_error
    else:
        coll.query.return_value = response if response else _MOCK_RESPONSE

    return coll


def _fake_dir_entry(name, *, is_dir=True, sqlite_exists=False):
    """A fake filesystem entry exposing only what discover_chroma_backends() touches."""
    entry = mock.MagicMock()
    entry.name = name
    entry.is_dir.return_value = is_dir
    entry.__truediv__.return_value.exists.return_value = sqlite_exists
    entry.__str__ = mock.Mock(return_value=name)
    return entry


def _fake_path_cls(entries):
    """A Path mock whose Path('.').iterdir() yields the given entries."""
    fake_path = mock.MagicMock()
    fake_path.return_value.iterdir.return_value = entries
    return fake_path


@pytest.fixture(autouse=True)
def _clear_cache():
    """The module-level cache is global; keep tests independent of each other."""
    rag_client._chroma_cache.clear()
    yield
    rag_client._chroma_cache.clear()


# Test discover_chroma_backends()

_STRING_APOLLO_11 = "apollo_11"
_STRING_APOLLO_STORE = "apollo_store"
_STRING_CHROMA_DB = "chroma_db"
_STRING_MISC_DATA = "misc_data"
_STRING_NASA = "nasa"
_STRING_NOTES = "notes"
_STRING_OPENAI_EMBEDDING_FUNCTION = "OpenAIEmbeddingFunction"
_STRING_PATH = "Path"
_STRING_PERSISTENT_CLIENT = "PersistentClient"
_STRING_SETTINGS = "Settings"
_STRING_UNAVAILABLE = "unavailable"
_INT_TEST_COUNT = 42

_BACKEND_CHROMA = f"{_STRING_CHROMA_DB}/{_STRING_NASA}"
_BACKEND_APOLLO = f"{_STRING_APOLLO_STORE}/{_STRING_NASA}"


def test_discover_happy_path_counts_and_keys(monkeypatch):
    """Matching dirs are enumerated and counted; non-matching dirs are skipped."""
    # Setup
    coll = mock.MagicMock()
    coll.name = _STRING_NASA
    coll.count.return_value = _INT_TEST_COUNT

    client = mock.MagicMock()
    client.list_collections.return_value = [coll]

    good = _fake_dir_entry(_STRING_CHROMA_DB)
    via_sqlite = _fake_dir_entry(_STRING_APOLLO_STORE, sqlite_exists=True)
    not_dir = _fake_dir_entry(_STRING_NOTES, is_dir=False)
    no_match = _fake_dir_entry(_STRING_MISC_DATA, sqlite_exists=False)

    monkeypatch.setattr(rag_client, _STRING_PATH, _fake_path_cls([good, via_sqlite, not_dir, no_match]))
    monkeypatch.setattr(rag_client, _STRING_SETTINGS, lambda: object())
    with mock.patch.object(rag_client.chromadb, _STRING_PERSISTENT_CLIENT, return_value=client):
        backends = rag_client.discover_chroma_backends()

    # Test - only the two matching directories become backends.
    assert set(backends) == {
        _BACKEND_CHROMA,
        _BACKEND_APOLLO,
    }

    joined_backends = "".join(backends)
    assert _STRING_NOTES not in joined_backends
    assert _STRING_MISC_DATA not in joined_backends

    doc_count_message = f"{_STRING_NASA} ({_INT_TEST_COUNT} docs)"
    happy = backends[_BACKEND_CHROMA]
    assert happy[_KEY_DIRECTORY] == _STRING_CHROMA_DB
    assert happy[KEY_COLLECTION_NAME] == _STRING_NASA
    assert happy[_KEY_DISPLAY_NAME] == doc_count_message
    assert happy[KEY_DOCUMENT_COUNT] == _INT_TEST_COUNT
    assert backends[_BACKEND_APOLLO][_KEY_DISPLAY_NAME] == doc_count_message


def test_discover_count_failure_falls_back_to_zero(monkeypatch):
    """A collection whose count() fails is recorded with 0 docs, not dropped."""
    coll = mock.MagicMock()
    coll.name = _STRING_NASA
    coll.count.side_effect = Exception("count unsupported")

    client = mock.MagicMock()
    client.list_collections.return_value = [coll]

    monkeypatch.setattr(rag_client, _STRING_PATH, _fake_path_cls([_fake_dir_entry(_STRING_CHROMA_DB)]))
    monkeypatch.setattr(rag_client, _STRING_SETTINGS, lambda: object())
    with mock.patch.object(rag_client.chromadb, _STRING_PERSISTENT_CLIENT, return_value=client):
        backends = rag_client.discover_chroma_backends()

    assert backends[_BACKEND_CHROMA][KEY_DOCUMENT_COUNT] == 0
    assert backends[_BACKEND_CHROMA][_KEY_DISPLAY_NAME] == f"{_STRING_NASA} (0 docs)"


def test_discover_connection_failure_marks_unavailable(monkeypatch):
    """A directory that cannot be opened yields a 'unavailable' entry, not a crash."""
    chroma_broken = "chroma broken"
    monkeypatch.setattr(rag_client, _STRING_PATH, _fake_path_cls([_fake_dir_entry(chroma_broken)]))
    monkeypatch.setattr(rag_client, _STRING_SETTINGS, lambda: object())
    with mock.patch.object(rag_client.chromadb, _STRING_PERSISTENT_CLIENT, side_effect=OSError("cannot open DB")):
        backends = rag_client.discover_chroma_backends()

    chroma_broken_unavailable = f"{chroma_broken}/{_STRING_UNAVAILABLE}"
    assert set(backends) == {chroma_broken_unavailable}
    entry = backends[chroma_broken_unavailable]
    assert entry[_KEY_DIRECTORY] == chroma_broken
    assert entry[KEY_COLLECTION_NAME] == ""
    assert entry[_KEY_DISPLAY_NAME].startswith(f"{chroma_broken} ({_STRING_UNAVAILABLE}:")
    assert entry[KEY_DOCUMENT_COUNT] == 0


def test_discover_no_backends_when_empty(monkeypatch):
    """With no matching directories, discover() returns an empty dict."""
    monkeypatch.setattr(rag_client, _STRING_PATH, _fake_path_cls([_fake_dir_entry(_STRING_NOTES, is_dir=False)]))
    assert rag_client.discover_chroma_backends() == {}


# Test initialize_rag_system()

def test_initialize_returns_tuple_and_caches(monkeypatch):
    """First call builds and caches a 3-tuple (collection, True, ''); second call is served from cache."""
    coll = mock.MagicMock()
    client = mock.MagicMock()
    client.get_or_create_collection.return_value = coll

    embedding_fn = mock.MagicMock()
    instantiations = 0

    def _make_client(path=None, settings=None):
        nonlocal instantiations
        instantiations += 1
        return client

    data_mission_path = "/data/missions"
    monkeypatch.setattr(rag_client, _STRING_SETTINGS, lambda: object())
    with mock.patch.object(rag_client.chromadb, _STRING_PERSISTENT_CLIENT, side_effect=_make_client), \
         mock.patch.object(rag_client, _STRING_OPENAI_EMBEDDING_FUNCTION, embedding_fn):
        first = rag_client.initialize_rag_system(data_mission_path, _STRING_NASA)
        second = rag_client.initialize_rag_system(data_mission_path, _STRING_NASA)

    # Return contract: (collection, success, error).
    assert isinstance(first, tuple) and len(first) == 3
    assert first == (coll, True, "")
    assert first[0] is coll and first[1] is True and first[2] == ""

    # Built once: embedding fn + persistent client; the second call is a cache hit.
    assert instantiations == 1
    assert embedding_fn.call_count == 1

    # Embedding was built with the default model and no explicit api_key.
    assert embedding_fn.call_args.kwargs[_KEY_MODEL_NAME] == DEFAULT_EMBEDDING_MODEL
    assert _KEY_API_KEY not in embedding_fn.call_args.kwargs


def test_initialize_propagates_connection_error(monkeypatch):
    """A failed connection is not cached; it propagates so chat.py can wrap it into the error tuple."""
    monkeypatch.setattr(rag_client, _STRING_SETTINGS, lambda: object())
    with mock.patch.object(rag_client, _STRING_OPENAI_EMBEDDING_FUNCTION, mock.MagicMock()), \
         mock.patch.object(rag_client.chromadb, _STRING_PERSISTENT_CLIENT, side_effect=OSError("cannot open DB")):
        with pytest.raises(OSError):
            rag_client.initialize_rag_system("/data/broken", _STRING_NASA)
    assert rag_client._chroma_cache == {}


# Test retrieve_documents()

def test_retrieve_no_filter_passes_none_where():
    """mission_filter=None reaches query() with where=None (no filtering)."""
    coll = _fake_collection()
    query_text = "how did it land"
    rag_client.retrieve_documents(coll, query_text)
    assert coll.query.call_args.kwargs[_KEY_WHERE] is None
    assert coll.query.call_args.kwargs[_KEY_QUERY_TEXTS] == [query_text]


def test_retrieve_passes_n_results_through():
    """n_results is forwarded to collection.query() unchanged."""
    coll = _fake_collection()
    rag_client.retrieve_documents(coll, 'q', n_results=7)
    assert coll.query.call_args.kwargs[_KEY_N_RESULTS] == 7


def test_retrieve_all_filter_is_ignored():
    """mission_filter 'all' sentinel is matched case-insensitively / 'no filter' -> where=None."""
    for value in ("all", "ALL", "All"):
        coll = _fake_collection()
        rag_client.retrieve_documents(coll, 'q', mission_filter=value)
        assert coll.query.call_args.kwargs[_KEY_WHERE] is None


def test_retrieve_mission_filter_uses_nested_shape():
    """A specific mission filter must be nested as {mission: {$eq: mission}}."""
    coll = _fake_collection()
    n_results = 5
    result = rag_client.retrieve_documents(coll, 'q', n_results=n_results, mission_filter=_STRING_APOLLO_11)

    assert result is _MOCK_RESPONSE # response passes through unchanged
    assert coll.query.call_args.kwargs[_KEY_WHERE] == {KEY_MISSION: {_KEY_EQ: _STRING_APOLLO_11}}
    assert coll.query.call_args.kwargs[_KEY_N_RESULTS] == n_results


def test_retrieve_query_error_returns_none():
    """A query failure returns None rather than raising."""
    coll = _fake_collection(query_error=Exception("boom"))
    assert rag_client.retrieve_documents(coll, 'q', mission_filter=_STRING_APOLLO_11) is None


# Test format_context()

def test_format_context_empty_returns_empty_string():
    """An empty document list yields an empty string."""
    assert rag_client.format_context([], []) == ""


def test_format_context_full_metadata_keeps_full_document():
    """Documents with full metadata render a source header and the full (untruncated) body."""
    pao_brief = "pao_brief.txt"
    meta = {
        KEY_SOURCE: pao_brief, 
        KEY_MISSION: _STRING_APOLLO_11,
        _KEY_DOCUMENT_CATEGORY: "public_affairs_officer",
    }
    launch_successful = "the launch was a success"
    out = rag_client.format_context([launch_successful], [meta])

    assert out.splitlines()[0] == "# Context"
    assert f"## Source 1: {pao_brief} | Mission: Apollo 11 | Category: Public Affairs Officer" in out
    assert launch_successful in out


def test_format_context_index_increments_across_docs():
    """The source header uses the 1-based enumeration index, not the raw document text."""
    docs = ["first", "second", "third"]
    out = rag_client.format_context(docs, [{}, {}, {}])
    source_label = f"## {KEY_SOURCE}".title()
    assert out.count(source_label) == len(docs)
    assert all(f"{source_label} {i}: " in out for i in range(1, len(docs) + 1))
    # one source header + one body line per document
    assert out.count('\n') == len(docs) * 2


def test_format_context_metadata_fallbacks():
    """Missing metadata falls back to unknown/unknown source/general."""
    out = rag_client.format_context(["body"], [{}])
    assert f"{KEY_MISSION}: {_STRING_UNKNOWN}".title() in out
    assert _STRING_UNKNOWN_SOURCE in out
    assert f"category: {_STRING_GENERAL}".title() in out


def test_format_context_truncates_long_document():
    """Documents longer than DOC_MAX_LEN are truncated with an ellipsis; exactly MAX is kept."""
    exactly_max = "x" * DOC_MAX_LEN
    one_over = exactly_max + 'x'

    full = rag_client.format_context([exactly_max], [{KEY_SOURCE: "s"}])
    assert full.endswith(exactly_max)
    assert not full.endswith(_STRING_ELLIPSIS)

    truncated = rag_client.format_context([one_over], [{KEY_SOURCE: "s"}])
    body = truncated.splitlines()[-1]
    assert body.endswith(_STRING_ELLIPSIS)
    assert len(body) == DOC_MAX_LEN # len(truncated string + ellipsis) = DOC_MAX_LEN