#!/usr/bin/env python3
"""
ChromaDB Embedding Pipeline for NASA Space Mission Data - Text Files Only

This script reads parsed text data from various NASA space mission folders and creates
a permanent ChromaDB collection with OpenAI embeddings for RAG applications.
Optimized to process only text files to avoid duplication with JSON versions.

Supported data sources:
- Apollo 11 extracted data (text files only)
- Apollo 13 extracted data (text files only)
- Apollo 11 Textract extracted data (text files only)
- Challenger transcribed audio data (text files only)
"""

import asyncio
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import chromadb
from chromadb.config import Settings
import time
from datetime import datetime
import argparse

from constants import (
    DEFAULT_EMBEDDING_MODEL,
    DOC_MAX_LEN,
    KEY_COLLECTION_NAME,
    KEY_DOCUMENT_COUNT,
    KEY_DOCUMENTS,
    KEY_MISSION,
    KEY_SOURCE,
    MISSION_APOLLO11,
    MISSION_APOLLO13,
    MISSION_APOLLO_11,
    MISSION_APOLLO_13,
    MISSION_CHALLENGER,
    MISSION_UNKNOWN,
)
from llm_client import get_client


_KEY_CHUNK_INDEX = "chunk_index"
_KEY_IDS = "ids"
_KEY_EMBEDDING_MODEL = "embedding_model"
_KEY_PERSIST_DIRECTORY = "persist_directory"


_STAT_ADDED = "added"
_STAT_DOCS_ADDED = "documents_added"
_STAT_DOCS_UPDATED = "documents_updated"
_STAT_DOCS_SKIPPED = "documents_skipped"
_STAT_ERRORS = "errors"
_STAT_FILES_PROCESSED = "files_processed"
_STAT_MISSION_ADDED = "added"
_STAT_MISSION_CHUNKS = "chunks"
_STAT_MISSION_FILES = "files"
_STAT_MISSION_SKIPPED = "skipped"
_STAT_MISSION_UPDATED = "updated"
_STAT_MISSIONS = "missions"
_STAT_SKIPPED = "skipped"
_STAT_TOTAL_CHUNKS = "total_chunks"
_STAT_UPDATED = "updated"

_UPDATE_MODE_REPLACE = "replace"
_UPDATE_MODE_SKIP = "skip"
_UPDATE_MODE_UPDATE = "update" # not used because it is arguably the real default

_DOC_OVERLAP_LEN = 200
_DEFAULT_BATCH_SIZE = 100
_EMBED_CONCURRENCY = 4
_NOT_AVAILABLE = "N/A"
_SENTENCE_SEPARATORS = ('. ', '.\n', '! ', '? ')


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('chroma_embedding_text_only.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ChromaEmbeddingPipelineTextOnly:
    """Pipeline for creating ChromaDB collections with OpenAI embeddings - Text files only"""
    
    def __init__(self, 
                 openai_api_key: Optional[str],
                 chroma_persist_directory: str = "./chroma_db",
                 collection_name: str = "nasa_space_missions_text",
                 embedding_model: str = DEFAULT_EMBEDDING_MODEL,
                 chunk_size: int = DOC_MAX_LEN,
                 chunk_overlap: int = _DOC_OVERLAP_LEN):
        """
        Initialize the embedding pipeline
        
        Args:
            openai_api_key: OpenAI API key
            chroma_persist_directory: Directory to persist ChromaDB
            collection_name: Name of the ChromaDB collection
            embedding_model: OpenAI embedding model to use
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between chunks
        """
        # ~~TODO: Store configuration parameters~~
        self.openai_api_key = openai_api_key
        self.chroma_persist_directory = chroma_persist_directory
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # ~~TODO: Initialize OpenAI client~~
        self.client = get_client(self.openai_api_key)

        # ~~TODO: Initialize ChromaDB client~~
        self.chroma_client = chromadb.PersistentClient(
            path=self.chroma_persist_directory,
            settings=Settings(),
        )

        # ~~TODO: Create or get collection~~
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(
            f"Initialized pipeline: collection='{self.collection_name}' "
            f"path='{self.chroma_persist_directory}' model='{self.embedding_model}'"
        )

    
    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Split text into chunks with metadata
        
        Args:
            text: Text to chunk
            metadata: Base metadata for the text
            
        Returns:
            List of (chunk_text, chunk_metadata) tuples
        """
        text = text.strip()
        if not text:
            return []
        
        # ~~TODO: Handle short texts that don't need chunking~~
        if len(text) <= self.chunk_size:
            return [(text, {**metadata, _KEY_CHUNK_INDEX: 0})]
        
        # ~~TODO: Implement chunking logic with overlap~~
        chunks: List[Tuple[str, Dict[str, Any]]] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            # ~~TODO: Try to break at sentence boundaries~~
            if end < len(text):
                window = text[start:end]
                min_pos = len(window) // 2
                for sep in _SENTENCE_SEPARATORS:
                    pos = window.rfind(sep, min_pos)
                    if pos != -1:
                        end = start + pos + len(sep)
                        break
                
            # ~~TODO: Create metadata for each chunk~~
            chunk = text[start:end].strip()
            if chunk:
                chunks.append((chunk, {**metadata, _KEY_CHUNK_INDEX: len(chunks)}))

            if end >= len(text):
                break
            start = end - self.chunk_overlap

        logger.debug(f"chunk_text: {len(text)} chars -> {len(chunks)} chunk(s)")
        return chunks

    
    def check_document_exists(self, doc_id: str) -> bool:
        """
        Check if a document with the given ID already exists in the collection
        
        Args:
            doc_id: Document ID to check
            
        Returns:
            True if document exists, False otherwise
        """
        try:
            # ~~TODO: Query collection for document ID~~
            result = self.collection.get(ids=[doc_id])

            # ~~TODO: Return True if exists, False otherwise~~
            exists = bool(result.get(_KEY_IDS))
            logger.debug(f"check_document_exists: {doc_id} -> {exists}")
            return exists
        except Exception as e:
            logger.error(f"Error checking document existence for {doc_id}: {e}")
            return False

    
    def update_document(self, doc_id: str, text: str, metadata: Dict[str, Any]) -> bool:
        """
        Update an existing document in the collection
        
        Args:
            doc_id: Document ID to update
            text: New text content
            metadata: New metadata
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get new embedding
            embedding = self.get_embedding(text)
            
            # Update the document
            self.collection.update(
                ids=[doc_id],
                documents=[text],
                metadatas=[metadata],
                embeddings=[embedding]
            )
            logger.debug(f"Updated document: {doc_id}")
            return True
        except Exception as e:
            logger.error(f"Error updating document {doc_id}: {e}")
            return False

    
    def delete_documents_by_source(self, source_pattern: str) -> int:
        """
        Delete all documents from a specific source (useful for re-processing files)
        
        Args:
            source_pattern: Pattern to match source names
            
        Returns:
            Number of documents deleted
        """
        try:
            # Get all documents
            all_docs = self.collection.get()
            
            # Find documents matching the source pattern
            ids_to_delete = []
            for i, metadata in enumerate(all_docs['metadatas']):
                if source_pattern in metadata.get('source', ''):
                    ids_to_delete.append(all_docs['ids'][i])
            
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                logger.info(f"Deleted {len(ids_to_delete)} documents matching source pattern: {source_pattern}")
                return len(ids_to_delete)
            else:
                logger.info(f"No documents found matching source pattern: {source_pattern}")
                return 0
                
        except Exception as e:
            logger.error(f"Error deleting documents by source: {e}")
            return 0

    
    def get_file_documents(self, file_path: Path) -> List[str]:
        """
        Get all document IDs for a specific file
        
        Args:
            file_path: Path to the file
            
        Returns:
            List of document IDs for the file
        """
        try:
            source = file_path.stem
            mission = self.extract_mission_from_path(file_path)
            
            # Get all documents
            all_docs = self.collection.get()
            
            # Find documents from this file
            file_doc_ids = []
            for i, metadata in enumerate(all_docs['metadatas']):
                if (metadata.get('source') == source and 
                    metadata.get('mission') == mission):
                    file_doc_ids.append(all_docs['ids'][i])
            
            return file_doc_ids
            
        except Exception as e:
            logger.error(f"Error getting file documents: {e}")
            return []


    async def embed_texts(self, texts: List[str], batch_size: int = _DEFAULT_BATCH_SIZE) -> List[List[float]]:
        """
        Embed many texts with batched, concurrent calls to the async client.

        Texts are split into batches of DEFAULT_BATCH_SIZE with at most
        EMBED_CONCURRENCY requests in flight. Order of returned vectors
        matches the order of texts.

        Args:
            texts: Texts to embed
        
        Returns:
            List of embedding vectors, one per input text
        """
        if not texts:
            return []

        semaphore = asyncio.Semaphore(_EMBED_CONCURRENCY)
        async def _embed_batch(batch: List[str]) -> List[List[float]]:
            async with semaphore:
                response = await self.client.embeddings.create(
                    model=self.embedding_model,
                    input=batch,
                )
            return [item.embedding for item in response.data]

        # ~~TODO: Process documents in batches~~ (from add_documents_to_collection())
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
        logger.debug(
            f"Embedding {len(texts)} text(s) in {len(batches)} batch(es), "
            f"concurrency={_EMBED_CONCURRENCY}"
        )
        batch_results = await asyncio.gather(*[_embed_batch(b) for b in batches])

        return [embedding for batch in batch_results for embedding in batch]


    def get_embedding(self, text: str) -> List[float]:
        """
        Get OpenAI embedding for text
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector
        """
        # ~~TODO: Call OpenAI embeddings API~~
        # ~~TODO: Return embedding vector~~
        # ~~TODO: Add error handling~~
        try:
            return asyncio.run(self.embed_texts([text]))[0]
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            raise


    def generate_document_id(self, file_path: Path, metadata: Dict[str, Any]) -> str:
        """
        Generate stable document ID based on file path and chunk position
        This allows for document updates without changing IDs
        """
        # ~~TODO: Create consistent ID format~~
        # ~~TODO: Use mission, source, and chunk_index~~
        # Format: mission_source_chunk_0001
        mission = metadata.get(KEY_MISSION) or self.extract_mission_from_path(file_path)
        source = metadata.get(KEY_SOURCE) or file_path.stem
        chunk_index = metadata.get(_KEY_CHUNK_INDEX, 0)
        return f"{mission}_{source}_chunk_{chunk_index:04d}"

    
    def process_text_file(self, file_path: Path) -> List[Tuple[str, Dict[str, Any]]]:
        """
        Process plain text files with enhanced metadata extraction
        
        Args:
            file_path: Path to text file
            
        Returns:
            List of (text, metadata) tuples
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if not content.strip():
                return []
            
            # Enhanced metadata extraction
            metadata = {
                'source': file_path.stem,
                'file_path': str(file_path),
                'file_type': 'text',
                'content_type': 'full_text',
                'mission': self.extract_mission_from_path(file_path),
                'data_type': self.extract_data_type_from_path(file_path),
                'document_category': self.extract_document_category_from_filename(file_path.name),
                'file_size': len(content),
                'processed_timestamp': datetime.now().isoformat()
            }
            
            return self.chunk_text(content, metadata)
            
        except Exception as e:
            logger.error(f"Error processing text file {file_path}: {e}")
            return []


    def extract_mission_from_path(self, file_path: Path) -> str:
        """Extract mission name from file path"""
        path_str = str(file_path).lower()
        if MISSION_APOLLO11 in path_str or MISSION_APOLLO_11 in path_str:
            return MISSION_APOLLO_11
        elif MISSION_APOLLO13 in path_str or MISSION_APOLLO_13 in path_str:
            return MISSION_APOLLO_13
        elif MISSION_CHALLENGER in path_str:
            return MISSION_CHALLENGER
        else:
            return MISSION_UNKNOWN


    def extract_data_type_from_path(self, file_path: Path) -> str:
        """Extract data type from file path"""
        path_str = str(file_path).lower()
        if 'transcript' in path_str:
            return 'transcript'
        elif 'textract' in path_str:
            return 'textract_extracted'
        elif 'audio' in path_str:
            return 'audio_transcript'
        elif 'flight_plan' in path_str:
            return 'flight_plan'
        else:
            return 'document'


    def extract_document_category_from_filename(self, filename: str) -> str:
        """Extract document category from filename for better organization"""
        filename_lower = filename.lower()
        
        # Apollo transcript types
        if 'pao' in filename_lower:
            return 'public_affairs_officer'
        elif 'cm' in filename_lower:
            return 'command_module'
        elif 'tec' in filename_lower:
            return 'technical'
        elif 'flight_plan' in filename_lower:
            return 'flight_plan'
        
        # Challenger audio segments
        elif 'mission_audio' in filename_lower:
            return 'mission_audio'
        
        # NASA archive documents
        elif 'ntrs' in filename_lower:
            return 'nasa_archive'
        elif '19900066485' in filename_lower:
            return 'technical_report'
        elif '19710015566' in filename_lower:
            return 'mission_report'
        
        # General categories
        elif 'full_text' in filename_lower:
            return 'complete_document'
        else:
            return 'general_document'


    def scan_text_files_only(self, base_path: str) -> List[Path]:
        """
        Scan data directories for text files only (avoiding JSON duplicates)
        
        Args:
            base_path: Base directory path
            
        Returns:
            List of text file paths to process
        """
        root = Path(base_path)
        files_to_process = []
        
        # Define directories to scan
        data_dirs = [
            'apollo11',
            'apollo13',
            'challenger'
        ]
        
        for data_dir in data_dirs:
            dir_path = root / data_dir
            if dir_path.exists():
                logger.info(f"Scanning directory: {dir_path}")
                
                # Find only text files
                text_files = list(dir_path.glob('**/*.txt'))
                files_to_process.extend(text_files)
                logger.info(f"Found {len(text_files)} text files in {data_dir}")
        
        # Filter out unwanted files
        filtered_files = []
        for file_path in files_to_process:
            # Skip system files and summaries
            if (file_path.name.startswith('.') or 
                'summary' in file_path.name.lower() or
                file_path.suffix.lower() != '.txt'):
                continue
            filtered_files.append(file_path)
        
        logger.info(f"Total text files to process: {len(filtered_files)}")
        
        # Log file breakdown by mission
        mission_counts = {}
        for file_path in filtered_files:
            mission = self.extract_mission_from_path(file_path)
            mission_counts[mission] = mission_counts.get(mission, 0) + 1
        
        logger.info("Files by mission:")
        for mission, count in mission_counts.items():
            logger.info(f"  {mission}: {count} files")
        
        return filtered_files


    async def add_documents_to_collection(
        self,
        documents: List[Tuple[str, Dict[str, Any]]],
        file_path: Path, update_mode: str = _UPDATE_MODE_SKIP,
        batch_size: int = _DEFAULT_BATCH_SIZE, 
    ) -> Dict[str, int]:
        """
        Add documents to ChromaDB collection in batches with update handling
        
        Args:
            documents: List of (text, metadata) tuples
            file_path: Path to the source file
            batch_size: Number of documents to process in each batch
            update_mode: How to handle existing documents:
                        'skip' - skip existing documents
                        'update' - update existing documents
                        'replace' - delete all existing documents from file and re-add
            
        Returns:
            Dictionary with counts of added, updated, and skipped documents
        """
        if not documents:
            return {_STAT_ADDED: 0, _STAT_UPDATED: 0, _STAT_SKIPPED: 0}
        
        stats = {_STAT_ADDED: 0, _STAT_UPDATED: 0, _STAT_SKIPPED: 0}
        
        # ~~TODO: Handle different update modes (skip, update, replace)~~
        ids = []
        texts = []
        metadatas = []

        # ~~TODO: For each document:~~
        # ~~  - Generate document ID~~
        for text, metadata in documents:
            ids.append(self.generate_document_id(file_path, metadata))
            texts.append(text)
            metadatas.append(metadata)

        # ~~  - Check if exists~~
        existing_docs = set(self.collection.get(ids=ids)[_KEY_IDS]) if ids else set()

        # "replace" clears existing documents in file path.
        if update_mode == _UPDATE_MODE_REPLACE and existing_docs:
            deleted = len(existing_docs)
            self.collection.delete(ids=list(existing_docs))
            existing_docs = set()
            logger.info(f"{update_mode} mode: deleted {deleted} documents in {file_path.name}")

        # Add or update. Classify.
        added_ids, added_texts, added_metas = [], [], []
        updated_ids, updated_texts, updated_metas = [], [], []
        for i, doc_id in enumerate(ids):
            exists = doc_id in existing_docs
            if exists and update_mode == _UPDATE_MODE_SKIP:
                stats[_STAT_SKIPPED] += 1
            elif exists:
                updated_ids.append(doc_id)
                updated_texts.append(texts[i])
                updated_metas.append(metadatas[i])
            else:
                added_ids.append(doc_id)
                added_texts.append(texts[i])
                added_metas.append(metadatas[i])

        # ~~  - Get embedding~~
        # ~~TODO: Process documents in batches (batching handled by embed_texts())~~
        added_embeddings, updated_embeddings = [], []
        if added_texts:
            added_embeddings = await self.embed_texts(added_texts, batch_size)

        if updated_texts:
            updated_embeddings = await self.embed_texts(updated_texts, batch_size)

        # ~~  - Add or update in collection~~
        if added_embeddings:
            self.collection.add(
                ids=added_ids,
                embeddings=added_embeddings,
                documents=added_texts,
                metadatas=added_metas,
            )
            stats[_STAT_ADDED] = len(added_ids)

        if updated_embeddings:
            self.collection.update(
                ids=updated_ids,
                embeddings=updated_embeddings,
                documents=updated_texts,
                metadatas=updated_metas,
            )
            stats[_STAT_UPDATED] = len(updated_ids)

        logger.info(
            f"{file_path.name}: added={stats[_STAT_ADDED]} "
            f"updated={stats[_STAT_UPDATED]} skipped={stats[_STAT_SKIPPED]}"
        )

        # ~~TODO: Return statistics~~
        return stats

    
    async def process_all_text_data(self, base_path: str, update_mode: str = _UPDATE_MODE_SKIP, batch_size: int = _DEFAULT_BATCH_SIZE) -> Dict[str, Any]:
        """
        Process all text files and add to ChromaDB
        
        Args:
            base_path: Base directory containing data folders
            update_mode: How to handle existing documents:
                        'skip' - skip existing documents (default)
                        'update' - update existing documents
                        'replace' - delete all existing documents from file and re-add
            
        Returns:
            Statistics about processed files
        """
        stats = {
            _STAT_FILES_PROCESSED: 0,
            _STAT_DOCS_ADDED: 0,
            _STAT_DOCS_UPDATED: 0,
            _STAT_DOCS_SKIPPED: 0,
            _STAT_ERRORS: 0,
            _STAT_TOTAL_CHUNKS: 0,
            _STAT_MISSIONS: {}
        }
        
        # ~~TODO: Get files to process~~
        file_paths = self.scan_text_files_only(base_path)

        # ~~TODO: Loop through each file~~
        for fp in file_paths:
            try:
                # ~~TODO: Process file and add to collection~~
                documents = self.process_text_file(fp)
                file_stats = await self.add_documents_to_collection(documents, fp, update_mode, batch_size)

                # ~~TODO: Update statistics~~
                stats[_STAT_FILES_PROCESSED] += 1
                stats[_STAT_DOCS_ADDED] += file_stats[_STAT_ADDED]
                stats[_STAT_DOCS_UPDATED] += file_stats[_STAT_UPDATED]
                stats[_STAT_DOCS_SKIPPED] += file_stats[_STAT_SKIPPED]
                stats[_STAT_TOTAL_CHUNKS] += file_stats[_STAT_ADDED] + file_stats[_STAT_UPDATED]

                mission = self.extract_mission_from_path(fp)
                mission_stats = stats[_STAT_MISSIONS].setdefault(
                    mission, 
                    {
                        _STAT_MISSION_FILES: 0,
                        _STAT_MISSION_CHUNKS: 0,
                        _STAT_MISSION_ADDED: 0,
                        _STAT_MISSION_UPDATED: 0,
                        _STAT_MISSION_SKIPPED: 0,
                    },
                )
                mission_stats[_STAT_MISSION_FILES] += 1
                mission_stats[_STAT_MISSION_CHUNKS] += file_stats[_STAT_ADDED] + file_stats[_STAT_UPDATED]
                mission_stats[_STAT_MISSION_ADDED] += file_stats[_STAT_ADDED]
                mission_stats[_STAT_MISSION_UPDATED] += file_stats[_STAT_UPDATED]
                mission_stats[_STAT_MISSION_SKIPPED] += file_stats[_STAT_SKIPPED]

                logger.info(f"Processed {fp.name}: {len(documents)} chunk(s)")                

            # ~~TODO: Handle errors gracefully~~
            except Exception as e:
                logger.error(f"Error processing {fp}: {e}")
                stats[_STAT_ERRORS] += 1
        
        return stats
    
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the ChromaDB collection"""
        # ~~TODO: Return collection name, document count, metadata~~
        try:
            document_count = self.collection.count()
        except Exception as e:
            logger.error(f"Error getting collection info: {e}")
            document_count = _NOT_AVAILABLE

        info = {
            KEY_COLLECTION_NAME: self.collection_name,
            KEY_DOCUMENT_COUNT: document_count,
            _KEY_EMBEDDING_MODEL: self.embedding_model,
            _KEY_PERSIST_DIRECTORY: self.chroma_persist_directory,
        }
        logger.debug(f"Collection info: {info}")

        return info

    
    async def query_collection(self, query_text: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Query the collection for testing
        
        Args:
            query_text: Query text
            n_results: Number of results to return
            
        Returns:
            Query results
        """
        # ~~TODO: Perform test query and return results~~
        # Embed inline: awaiting here lets the query share the caller's event loop.
        query_embedding = (await self.embed_texts([query_text]))[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
        )
        count = len(results[KEY_DOCUMENTS][0]) if results.get(KEY_DOCUMENTS) else 0
        logger.debug(f"query_collection: {count} results for '{query_text}'")

        return results


    def get_collection_stats(self) -> Dict[str, Any]:
        """Get detailed statistics about the collection"""
        try:
            # Get all documents to analyze
            all_docs = self.collection.get()
            
            if not all_docs['metadatas']:
                return {'error': 'No documents in collection'}
            
            stats = {
                'total_documents': len(all_docs['metadatas']),
                'missions': {},
                'data_types': {},
                'document_categories': {},
                'file_types': {}
            }
            
            # Analyze metadata
            for metadata in all_docs['metadatas']:
                mission = metadata.get('mission', 'unknown')
                data_type = metadata.get('data_type', 'unknown')
                doc_category = metadata.get('document_category', 'unknown')
                file_type = metadata.get('file_type', 'unknown')
                
                # Count by mission
                stats['missions'][mission] = stats['missions'].get(mission, 0) + 1
                
                # Count by data type
                stats['data_types'][data_type] = stats['data_types'].get(data_type, 0) + 1
                
                # Count by document category
                stats['document_categories'][doc_category] = stats['document_categories'].get(doc_category, 0) + 1
                
                # Count by file type
                stats['file_types'][file_type] = stats['file_types'].get(file_type, 0) + 1
            
            return stats
            
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'error': str(e)}

async def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='ChromaDB Embedding Pipeline for NASA Data')
    parser.add_argument('--data-path', default='.', help='Path to data directories')
    parser.add_argument('--openai-key', help='OpenAI API key; default reads from environment variables')
    parser.add_argument('--chroma-dir', default='./chroma_db_openai', help='ChromaDB persist directory')
    parser.add_argument('--collection-name', default='nasa_space_missions_text', help='Collection name')
    parser.add_argument('--embedding-model', default=DEFAULT_EMBEDDING_MODEL, help='OpenAI embedding model')
    parser.add_argument('--chunk-size', type=int, default=DOC_MAX_LEN, help='Text chunk size')
    parser.add_argument('--chunk-overlap', type=int, default=_DOC_OVERLAP_LEN, help='Chunk overlap size')
    parser.add_argument('--batch-size', type=int, default=_DEFAULT_BATCH_SIZE, help='Batch size for processing')
    parser.add_argument('--update-mode', choices=['skip', 'update', 'replace'], default='skip',
                       help='How to handle existing documents: skip, update, or replace')
    parser.add_argument('--test-query', help='Test query after processing')
    parser.add_argument('--stats-only', action='store_true', help='Only show collection statistics')
    parser.add_argument('--delete-source', help='Delete all documents from a specific source pattern')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    logger.info("Initializing ChromaDB Embedding Pipeline...")
    pipeline = ChromaEmbeddingPipelineTextOnly(
        openai_api_key=args.openai_key,
        chroma_persist_directory=args.chroma_dir,
        collection_name=args.collection_name,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )
    
    # Handle delete source operation
    if args.delete_source:
        deleted_count = pipeline.delete_documents_by_source(args.delete_source)
        logger.info(f"Deleted {deleted_count} documents matching source pattern: {args.delete_source}")
        return
    
    # If stats only, show collection statistics and exit
    if args.stats_only:
        logger.info("Collection Statistics:")
        stats = pipeline.get_collection_stats()
        for key, value in stats.items():
            logger.info(f"{key}: {value}")
        return
    
    # Process all data
    logger.info(f"Starting text data processing with update mode: {args.update_mode}")
    start_time = time.time()
    
    stats = await pipeline.process_all_text_data(
        args.data_path, 
        update_mode=args.update_mode, 
        batch_size=args.batch_size
    )
    
    end_time = time.time()
    processing_time = end_time - start_time
    
    # Print results
    logger.info("=" * 60)
    logger.info("PROCESSING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Files processed: {stats[_STAT_FILES_PROCESSED]}")
    logger.info(f"Total chunks created: {stats[_STAT_TOTAL_CHUNKS]}")
    logger.info(f"Documents added to collection: {stats[_STAT_DOCS_ADDED]}")
    logger.info(f"Documents updated in collection: {stats[_STAT_DOCS_UPDATED]}")
    logger.info(f"Documents skipped (already exist): {stats[_STAT_DOCS_SKIPPED]}")
    logger.info(f"Errors: {stats[_STAT_ERRORS]}")
    logger.info(f"Processing time: {processing_time:.2f} seconds")
    
    # Mission breakdown
    logger.info("\nMission breakdown:")
    for mission, mission_stats in stats[_STAT_MISSIONS].items():
        logger.info(f"  {mission}: {mission_stats[_STAT_MISSION_FILES]} files, {mission_stats[_STAT_MISSION_CHUNKS]} chunks")
        logger.info(f"    Added: {mission_stats[_STAT_MISSION_ADDED]}, Updated: {mission_stats[_STAT_MISSION_UPDATED]}, Skipped: {mission_stats[_STAT_MISSION_SKIPPED]}")
    
    # Collection info
    collection_info = pipeline.get_collection_info()
    logger.info(f"\nCollection: {collection_info.get(KEY_COLLECTION_NAME, _NOT_AVAILABLE)}")
    logger.info(f"Total documents in collection: {collection_info.get(KEY_DOCUMENT_COUNT, _NOT_AVAILABLE)}")
    
    # Test query if provided
    if args.test_query:
        logger.info(f"\nTesting query: '{args.test_query}'")
        results = await pipeline.query_collection(args.test_query)
        if results and KEY_DOCUMENTS in results:
            logger.info(f"Found {len(results[KEY_DOCUMENTS][0])} results:")
            for i, doc in enumerate(results[KEY_DOCUMENTS][0][:3]):  # Show top 3
                logger.info(f"Result {i+1}: {doc[:200]}...")
    
    logger.info("Pipeline completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())