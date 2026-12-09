import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from typing import Dict, List, Optional
from pathlib import Path

from embedding_pipeline import DEFAULT_EMBEDDING_MODEL

# Cache of (chroma_dir, collection_name) -> (collection, success, error).
_chroma_cache: Dict[tuple[str, str], tuple[Collection, bool, str]] = {}

_KEY_DIRECTORY = "directory"
_KEY_COLLECTION_NAME = "collection_name"
_KEY_DISPLAY_NAME = "display_name"
_KEY_DOCUMENT_CATEGORY = "document_category"
_KEY_DOCUMENT_COUNT = "document_count"
_KEY_EQ = "$eq"
_KEY_MISSION = "mission"
_KEY_SOURCE = "source"

_MAX_DOC_LEN = 1021 # 1024 - 3 (for ellipsis...)

_STRING_ELLIPSIS = "..."
_STRING_GENERAL = "general"
_STRING_UNKNOWN = "unknown"
_STRING_UNKNOWN_SOURCE = "unknown source"


def discover_chroma_backends() -> Dict[str, Dict[str, str]]:
    """Discover available ChromaDB backends in the project directory"""
    backends = {}
    current_dir = Path(".")
    
    # Look for ChromaDB directories
    # ~~TODO: Create list of directories that match specific criteria (directory type and name pattern)~~
    candidates = [entry for entry in current_dir.iterdir() if entry.is_dir() and (entry.name.lower().startswith("chroma") or (entry / "chroma.sqlite3").exists())]

    # ~~TODO: Loop through each discovered directory~~
    for entry in candidates:
        # ~~TODO: Wrap connection attempt in try-except block for error handling~~
        try:
            # ~~TODO: Initialize database client with directory path and configuration settings~~
            client = chromadb.PersistentClient(path=str(entry), settings=Settings())
            # ~~TODO: Retrieve list of available collections from the database~~
            collections = client.list_collections()

            # ~~TODO: Loop through each collection found~~
            for c in collections:
                # ~~TODO: Create unique identifier key combining directory and collection names~~
                coll_id = f"{entry.name}/{c.name}"

                try:
                    count = c.count()

                except Exception:
                    count = 0

                # ~~TODO: Build information dictionary containing:~~
                    # ~~TODO: Store directory path as string~~
                    # ~~TODO: Store collection name~~
                    # ~~TODO: Create user-friendly display name~~
                    # ~~TODO: Get document count with fallback for unsupported operations~~
                # ~~TODO: Add collection information to backends dictionary~~
                display_name = f"{c.name} ({count} docs)"
                backends[coll_id] = {
                    _KEY_DIRECTORY: str(entry),
                    _KEY_COLLECTION_NAME: c.name,
                    _KEY_DISPLAY_NAME: display_name,
                    _KEY_DOCUMENT_COUNT: count,
                }

        # ~~TODO: Handle connection or access errors gracefully~~
        except Exception as e:
            # ~~TODO: Create fallback entry for inaccessible directories~~
            # ~~TODO: Include error information in display name with truncation~~
            # ~~TODO: Set appropriate fallback values for missing information~~
            error_short = str(e)[:40]
            coll_id = f"{entry.name}/unavailable"
            backends[coll_id] = {
                _KEY_DIRECTORY: str(entry),
                _KEY_COLLECTION_NAME: "",
                _KEY_DISPLAY_NAME: f"{entry.name} (unavailable: {error_short})",
                _KEY_DOCUMENT_COUNT: 0,
            }
    # ~~TODO: Return complete backends dictionary with all discovered collections~~
    return backends
    

def initialize_rag_system(chroma_dir: str, collection_name: str) -> tuple:
    """Initialize the RAG system with specified backend (cached for performance)"""
    cache_key = (chroma_dir, collection_name)

    # ~~TODO: Create a chomadb persistentclient~~
    if not cache_key in _chroma_cache:
        embedding_fn = OpenAIEmbeddingFunction(model_name=DEFAULT_EMBEDDING_MODEL)
        client = chromadb.PersistentClient(path=chroma_dir, settings=Settings())
        collection = client.get_or_create_collection(name=collection_name, embedding_function=embedding_fn)
        coll_data = (collection, True, "")
        _chroma_cache[cache_key] = coll_data
    
    # ~~TODO: Return the collection with the collection_name~~
    return _chroma_cache[cache_key]


def retrieve_documents(collection, query: str, n_results: int = 3, 
                      mission_filter: Optional[str] = None) -> Optional[Dict]:
    """Retrieve relevant documents from ChromaDB with optional filtering"""

    # ~~TODO: Initialize filter variable to None (represents no filtering)~~
    where_filter = None

    # ~~TODO: Check if filter parameter exists and is not set to "all" or equivalent~~
    if mission_filter and mission_filter.lower() != "all":
        # ~~TODO: If filter conditions are met, create filter dictionary with appropriate field-value pairs~~
        where_filter = {_KEY_MISSION: {_KEY_EQ: mission_filter}}

    # ~~TODO: Execute database query with the following parameters:~~
    try:
        response = collection.query(
            # ~~TODO: Pass search query in the required format~~
            query_texts=[query],
            # ~~TODO: Set maximum number of results to return~~
            n_results=n_results,
            # ~~TODO: Apply conditional filter (None for no filtering, dictionary for specific filtering)~~
            where=where_filter,
        )

        # ~~TODO: Return query results to caller~~
        return response
    except Exception as e:
        return None


def format_context(documents: List[str], metadatas: List[Dict]) -> str:
    """Format retrieved documents into context"""
    if not documents:
        return ""
    
    # ~~TODO: Initialize list with header text for context section~~
    context = ["# Context"]

    # ~~TODO: Loop through paired documents and their metadata using enumeration~~
    for i, (document, metadata) in enumerate(zip(documents, metadatas), start=1):
        # ~~TODO: Extract mission information from metadata with fallback value~~
        mission = metadata.get(_KEY_MISSION) or _STRING_UNKNOWN

        # ~~TODO: Clean up mission name formatting (replace underscores, capitalize)~~
        mission = mission.replace("_", " ").title()

        # ~~TODO: Extract source information from metadata with fallback value~~
        source = metadata.get(_KEY_SOURCE) or _STRING_UNKNOWN_SOURCE

        # ~~TODO: Extract category information from metadata with fallback value~~
        category = metadata.get(_KEY_DOCUMENT_CATEGORY) or _STRING_GENERAL

        # ~~TODO: Clean up category name formatting (replace underscores, capitalize)~~
        category = category.replace("_", " ").title()
        
        # ~~TODO: Create formatted source header with index number and extracted information~~
        # ~~TODO: Add source header to context parts list~~
        context.append(f"## {_KEY_SOURCE} {i}: ".title() + source + f" | {_KEY_MISSION}: {mission} | category: {category}".title())        
        
        # ~~TODO: Check document length and truncate if necessary~~
        ctx_doc = document if len(document) <= _MAX_DOC_LEN else document[:_MAX_DOC_LEN] + _STRING_ELLIPSIS

        # ~~TODO: Add truncated or full document content to context parts list~~
        context.append(ctx_doc)

    # ~~TODO: Join all context parts with newlines and return formatted string~~
    return "\n".join(context)