"""ChromaDB local vector store manager with explicit embedding management."""

import logging
from pathlib import Path
from typing import Dict, List, Optional
import chromadb
from chromadb.api.models.Collection import Collection

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.embeddings.models import BaseEmbeddingProvider
from disuruhsuruh_rag.vector_store import collection as collection_module
from disuruhsuruh_rag.vector_store.collection import (
    COSINE_DISTANCE_METRIC,
    generate_collection_name,
    generate_temporary_collection_name,
)
from disuruhsuruh_rag.vector_store.models import (
    CollectionConfigurationError,
    CollectionInfo,
    VectorDimensionMismatchError,
    VectorSearchMatch,
    VectorStoreError,
    VectorStoreInsertionError,
)

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """Manages persistent ChromaDB vector storage with explicit embedding management."""

    def __init__(
        self,
        persist_directory: Optional[Path] = None,
        settings: Optional[Settings] = None,
    ):
        cfg = settings or get_settings()
        self._persist_dir = Path(persist_directory or cfg.chroma_persist_directory)

        # Ensure persistence directory exists
        self._persist_dir.mkdir(parents=True, exist_ok=True)

        try:
            # Initialize persistent client
            self._client = chromadb.PersistentClient(path=str(self._persist_dir.resolve()))
        except Exception as e:
            raise VectorStoreError(
                f"Failed to initialize persistent ChromaDB client at '{self._persist_dir}': {e}"
            ) from e

    @property
    def provider_name(self) -> str:
        """Identifier for the active vector store backend."""
        return "chroma"

    def resolve_collection_name(self, embedding_provider: BaseEmbeddingProvider) -> str:
        """Resolve the deterministic physical ChromaDB collection name."""
        return generate_collection_name(
            provider_name=embedding_provider.provider_name,
            model_name=embedding_provider.model_name,
            dimensions=embedding_provider.dimensions,
        )

    def is_staging_safe_to_cleanup(
        self,
        temp_collection_name: str,
        target_name: str,
    ) -> bool:
        """Return True when temporary ChromaDB collection is distinct from target_name."""
        return bool(temp_collection_name and temp_collection_name != target_name)

    @property
    def persist_directory(self) -> Path:
        """The persistent storage directory path."""
        return self._persist_dir

    @property
    def client(self) -> object:
        """The underlying ChromaDB client."""
        return self._client

    def collection_exists(self, collection_name: str) -> bool:
        """Return True if the named ChromaDB collection exists."""
        try:
            existing_names = [c.name for c in self._client.list_collections()]
            return collection_name in existing_names
        except Exception as e:
            raise VectorStoreError(
                f"Failed to inspect ChromaDB collections: {e}"
            ) from e

    def ensure_collection(
        self,
        embedding_provider: BaseEmbeddingProvider,
        force_reset: bool = False,
    ) -> CollectionInfo:
        """Get or create the target collection and return its CollectionInfo."""
        collection = self.get_or_create_collection(
            embedding_provider=embedding_provider,
            force_reset=force_reset,
        )
        return self.get_collection_info(collection)

    def validate_collection(
        self,
        collection_name: str,
        embedding_provider: BaseEmbeddingProvider,
    ) -> CollectionInfo:
        """Validate an existing ChromaDB collection's distance metric and dimensions."""
        try:
            collection = self._client.get_collection(name=collection_name)
        except Exception as e:
            raise VectorStoreError(
                f"Failed to access ChromaDB collection '{collection_name}': {e}"
            ) from e

        collection_module.validate_collection_compatibility(
            collection=collection,
            expected_dimensions=embedding_provider.dimensions,
            expected_metric=COSINE_DISTANCE_METRIC,
        )
        return self.get_collection_info(collection)

    def get_collection_count(self, collection_name: str) -> int:
        """Return the number of records in the named ChromaDB collection."""
        try:
            collection = self._client.get_collection(name=collection_name)
            return int(collection.count())
        except Exception as e:
            raise VectorStoreError(
                f"Failed to count records in ChromaDB collection '{collection_name}': {e}"
            ) from e

    def upsert_documents(
        self,
        collection_name: str,
        ids: List[str],
        documents: List[str],
        metadatas: Optional[List[Dict[str, object]]],
        embeddings: List[List[float]],
        expected_dimensions: Optional[int] = None,
    ) -> None:
        """Insert or update records with explicit embeddings in the named collection."""
        try:
            collection = self._client.get_collection(name=collection_name)
        except Exception as e:
            raise VectorStoreInsertionError(
                f"Failed to access ChromaDB collection '{collection_name}' for upsert: {e}"
            ) from e

        self.upsert_records(
            collection=collection,
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
            expected_dimensions=expected_dimensions,
        )

    def query_similar(
        self,
        collection_name: str,
        query_embedding: List[float],
        top_k: int,
    ) -> List[VectorSearchMatch]:
        """Search for the top_k most similar documents in ChromaDB."""
        try:
            collection = self._client.get_collection(name=collection_name)
            raw_results = collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            raise VectorStoreError(f"ChromaDB search query failed: {e}") from e

        ids_list = raw_results.get("ids", [[]])[0]
        docs_list = raw_results.get("documents", [[]])[0]
        metas_list = raw_results.get("metadatas", [[]])[0]
        dists_list = raw_results.get("distances", [[]])[0]

        matches: List[VectorSearchMatch] = []
        for doc_id, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            dist_float = float(dist)
            similarity = round(1.0 - dist_float, 6)
            cleaned_meta = {}
            if isinstance(meta, dict):
                cleaned_meta = {k: v for k, v in meta.items() if k != "_placeholder"}
            matches.append(
                VectorSearchMatch(
                    id=str(doc_id),
                    text=str(text),
                    metadata=cleaned_meta,
                    cosine_distance=round(dist_float, 6),
                    similarity=similarity,
                )
            )

        matches.sort(key=lambda m: m.cosine_distance)
        return matches

    def prepare_rebuild_collection(
        self,
        embedding_provider: BaseEmbeddingProvider,
        rebuild_tag: str,
    ) -> str:
        """Create a temporary ChromaDB staging collection and return its name."""
        temp_col = self.create_temporary_rebuild_collection(
            embedding_provider=embedding_provider,
            rebuild_tag=rebuild_tag,
        )
        return temp_col.name

    def promote_rebuild_collection(
        self,
        temp_collection_name: str,
        target_name: str,
        embedding_provider: BaseEmbeddingProvider,
    ) -> str:
        """Validate and promote a temporary ChromaDB collection to active target_name."""
        try:
            temp_col = self._client.get_collection(name=temp_collection_name)
        except Exception as e:
            raise VectorStoreError(
                f"Temporary rebuild collection '{temp_collection_name}' not found: {e}"
            ) from e

        promoted = self.promote_temporary_collection(
            temp_collection=temp_col,
            target_name=target_name,
            expected_provider=embedding_provider,
        )
        return promoted.name

    def get_or_create_collection(
        self,
        embedding_provider: BaseEmbeddingProvider,
        force_reset: bool = False,
    ) -> Collection:
        """Get an existing collection or create a new one for the active embedding provider.

        Args:
            embedding_provider: Configured embedding provider instance.
            force_reset: If True, delete and recreate the specific collection for this provider.

        Returns:
            ChromaDB Collection object configured for cosine distance without automatic embedding functions.
        """
        collection_name = generate_collection_name(
            provider_name=embedding_provider.provider_name,
            model_name=embedding_provider.model_name,
            dimensions=embedding_provider.dimensions,
        )

        expected_metadata = {
            "hnsw:space": COSINE_DISTANCE_METRIC,
            "embedding_provider": embedding_provider.provider_name,
            "embedding_model": embedding_provider.model_name,
            "embedding_dimensions": embedding_provider.dimensions,
        }

        if force_reset:
            try:
                existing_names = [c.name for c in self._client.list_collections()]
                if collection_name in existing_names:
                    logger.info(f"Force-resetting collection '{collection_name}'...")
                    self._client.delete_collection(name=collection_name)
            except Exception as e:
                logger.warning(f"Could not delete collection '{collection_name}' during force reset: {e}")

        try:
            # Explicitly create or get collection with NO automatic embedding function
            collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata=expected_metadata,
                embedding_function=None,  # Explicit embeddings only
            )
        except Exception as e:
            raise VectorStoreError(
                f"Failed to get or create ChromaDB collection '{collection_name}': {e}"
            ) from e

        # Validate that distance metric and metadata align
        collection_module.validate_collection_compatibility(
            collection=collection,
            expected_dimensions=embedding_provider.dimensions,
            expected_metric=COSINE_DISTANCE_METRIC,
        )

        return collection

    def create_temporary_rebuild_collection(
        self,
        embedding_provider: BaseEmbeddingProvider,
        rebuild_tag: str,
    ) -> Collection:
        """Create a temporary collection for safe rebuild during force re-indexing.

        Uses generate_temporary_collection_name to guarantee length <= 63.

        Args:
            embedding_provider: Active embedding provider.
            rebuild_tag: Unique deterministic suffix or timestamp tag.

        Returns:
            A clean temporary Collection ready for populating.
        """
        base_name = generate_collection_name(
            provider_name=embedding_provider.provider_name,
            model_name=embedding_provider.model_name,
            dimensions=embedding_provider.dimensions,
        )
        temp_name = generate_temporary_collection_name(
            target_name=base_name,
            tag=rebuild_tag,
            purpose="tmp",
        )

        # Clean up any leftover temporary collection with this name
        existing_names = [c.name for c in self._client.list_collections()]
        if temp_name in existing_names:
            try:
                self._client.delete_collection(name=temp_name)
            except Exception:
                pass

        expected_metadata = {
            "hnsw:space": COSINE_DISTANCE_METRIC,
            "embedding_provider": embedding_provider.provider_name,
            "embedding_model": embedding_provider.model_name,
            "embedding_dimensions": embedding_provider.dimensions,
        }

        try:
            return self._client.create_collection(
                name=temp_name,
                metadata=expected_metadata,
                embedding_function=None,
            )
        except Exception as e:
            raise VectorStoreError(
                f"Failed to create temporary rebuild collection '{temp_name}': {e}"
            ) from e

    def promote_temporary_collection(
        self,
        temp_collection: Collection,
        target_name: str,
        expected_provider: BaseEmbeddingProvider,
    ) -> Collection:
        """Safely promote a validated temporary collection to become the active collection.

        Promotion Strategy:
        1. If the target collection exists, rename it to a bounded temporary backup name (`_bak_<tag>`).
        2. Rename the temporary collection to the active `target_name`.
        3. Attempt deletion of the backup collection. If cleanup fails, warn clearly without invalidating promotion.
        4. In the event step 2 fails, roll back by restoring the backup collection to `target_name`.

        Args:
            temp_collection: Validated temporary Collection.
            target_name: Active collection name.
            expected_provider: Embedding provider to update metadata tags.

        Returns:
            Promoted Collection object.

        Raises:
            VectorStoreError: If promotion fails.
        """
        existing_names = [c.name for c in self._client.list_collections()]
        backup_name = None

        try:
            if target_name in existing_names:
                backup_name = generate_temporary_collection_name(
                    target_name=target_name,
                    tag=temp_collection.name[-8:],
                    purpose="bak",
                )
                # If a stale backup exists with this name, clean it first
                if backup_name in existing_names:
                    self._client.delete_collection(name=backup_name)

                old_col = self._client.get_collection(name=target_name)
                # Step 1: Rename old active to backup
                old_col.modify(name=backup_name)

            # Step 2: Rename temp collection to active target name
            temp_collection.modify(name=target_name)

            # Step 3: Delete backup collection after successful promotion
            if backup_name:
                try:
                    self._client.delete_collection(name=backup_name)
                except Exception as cleanup_err:
                    # Clear distinction: Promotion succeeded, but backup cleanup encountered an error
                    logger.warning(
                        f"Collection promotion succeeded, but backup cleanup for '{backup_name}' failed: {cleanup_err}"
                    )

            return self._client.get_collection(name=target_name)

        except Exception as promo_err:
            # Step 4: Rollback - if backup exists and target is missing, restore backup
            if backup_name:
                curr_names = [c.name for c in self._client.list_collections()]
                if target_name not in curr_names and backup_name in curr_names:
                    try:
                        bak_col = self._client.get_collection(name=backup_name)
                        bak_col.modify(name=target_name)
                        logger.info(f"Rollback successful: restored '{target_name}' from '{backup_name}'.")
                    except Exception as rb_err:
                        logger.error(
                            f"Rollback failure after promotion error: failed to restore backup '{backup_name}' to '{target_name}': {rb_err}"
                        )

            raise VectorStoreError(
                f"Failed to promote temporary collection '{temp_collection.name}' to '{target_name}': {promo_err}"
            ) from promo_err

    def cleanup_collection(self, collection_name: str) -> None:
        """Safely delete a collection by name if it exists."""
        try:
            existing_names = [c.name for c in self._client.list_collections()]
            if collection_name in existing_names:
                self._client.delete_collection(name=collection_name)
        except Exception as e:
            logger.warning(f"Failed to clean up collection '{collection_name}': {e}")

    def get_collection_info(self, collection: Collection) -> CollectionInfo:
        """Inspect and return basic collection information."""
        try:
            count = collection.count()
            metadata = getattr(collection, "metadata", {}) or {}
            distance = metadata.get("hnsw:space", COSINE_DISTANCE_METRIC)
            return CollectionInfo(
                name=collection.name,
                record_count=count,
                distance_metric=str(distance),
                metadata=metadata,
            )
        except Exception as e:
            raise VectorStoreError(
                f"Failed to retrieve collection info for '{collection.name}': {e}"
            ) from e

    def upsert_records(
        self,
        collection: Collection,
        ids: List[str],
        documents: List[str],
        metadatas: Optional[List[Dict[str, object]]],
        embeddings: List[List[float]],
        expected_dimensions: Optional[int] = None,
    ) -> None:
        """Insert or update records with explicit embeddings in ChromaDB.

        Args:
            collection: Target ChromaDB Collection.
            ids: Unique record identifiers.
            documents: Text contents.
            metadatas: Metadata dictionaries for each record (can be None or list of dicts).
            embeddings: Explicitly computed embedding vectors.
            expected_dimensions: Optional check for vector dimensions.

        Raises:
            VectorDimensionMismatchError: If any vector does not match expected_dimensions.
            VectorStoreInsertionError: If ChromaDB upsert fails.
        """
        if not ids:
            return

        count = len(ids)
        if len(documents) != count or len(embeddings) != count:
            raise VectorStoreInsertionError(
                f"Length mismatch: ids={count}, documents={len(documents)}, embeddings={len(embeddings)}."
            )

        if metadatas is not None and len(metadatas) != count:
            raise VectorStoreInsertionError(
                f"Length mismatch: ids={count}, metadatas={len(metadatas)}."
            )

        # ChromaDB requires metadatas to be either None or non-empty dicts per entry
        cleaned_metadatas = None
        if metadatas is not None:
            has_non_empty = any(bool(m) for m in metadatas)
            if has_non_empty:
                cleaned_metadatas = [
                    m if bool(m) else {"_placeholder": "true"} for m in metadatas
                ]
            else:
                cleaned_metadatas = None

        if expected_dimensions is not None:
            for idx, vec in enumerate(embeddings):
                if len(vec) != expected_dimensions:
                    raise VectorDimensionMismatchError(
                        f"Embedding vector at index {idx} dimension mismatch: "
                        f"expected {expected_dimensions}, got {len(vec)}."
                    )

        try:
            kwargs = {
                "ids": ids,
                "documents": documents,
                "embeddings": embeddings,
            }
            if cleaned_metadatas is not None:
                kwargs["metadatas"] = cleaned_metadatas

            collection.upsert(**kwargs)
        except Exception as e:
            raise VectorStoreInsertionError(
                f"Failed to upsert records into collection '{collection.name}': {e}"
            ) from e
