"""Qdrant remote vector store manager with explicit embedding management."""

import logging
import uuid
from typing import Dict, List, Optional

from disuruhsuruh_rag.config.settings import Settings, get_settings
from disuruhsuruh_rag.embeddings.models import BaseEmbeddingProvider
from disuruhsuruh_rag.vector_store.collection import (
    COSINE_DISTANCE_METRIC,
    generate_collection_name,
    generate_temporary_collection_name,
)
from disuruhsuruh_rag.vector_store.models import (
    CollectionConfigurationError,
    CollectionInfo,
    PromotionAmbiguousError,
    PromotionNotAppliedError,
    VectorDimensionMismatchError,
    VectorSearchMatch,
    VectorStoreConfigurationError,
    VectorStoreError,
    VectorStoreInsertionError,
)

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """Manages remote Qdrant vector storage with logical alias resolution and explicit embeddings."""

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection_alias: Optional[str] = None,
        settings: Optional[Settings] = None,
        client: Optional[object] = None,
    ):
        cfg = settings or get_settings()
        raw_alias = collection_alias if collection_alias is not None else cfg.qdrant_collection_alias
        clean_alias = (raw_alias or "").strip()
        if not clean_alias:
            raise VectorStoreConfigurationError(
                "Qdrant logical collection alias cannot be empty."
            )
        self._collection_alias = clean_alias

        if client is not None:
            self._client = client
            self._url = (url or cfg.qdrant_url or "").strip()
            return

        resolved_url = (url if url is not None else cfg.qdrant_url) or ""
        resolved_api_key = (api_key if api_key is not None else cfg.qdrant_api_key) or ""

        clean_url = resolved_url.strip()
        clean_api_key = resolved_api_key.strip()

        if not clean_url:
            raise VectorStoreConfigurationError(
                "Qdrant URL is missing. Set QDRANT_URL environment variable."
            )
        if not clean_api_key:
            raise VectorStoreConfigurationError(
                "Qdrant API key is missing. Set QDRANT_API_KEY environment variable."
            )

        self._url = clean_url

        try:
            from qdrant_client import QdrantClient

            self._client = QdrantClient(url=clean_url, api_key=clean_api_key)
        except ImportError as e:
            raise VectorStoreConfigurationError(
                "qdrant-client package is not installed. Install via pip install qdrant-client"
            ) from e
        except Exception as e:
            raise VectorStoreConfigurationError(
                f"Failed to initialize Qdrant client: {type(e).__name__}"
            ) from e

    @property
    def provider_name(self) -> str:
        """Identifier for the active vector store backend."""
        return "qdrant"

    @property
    def collection_alias(self) -> str:
        """Configured stable logical alias name."""
        return self._collection_alias

    @property
    def client(self) -> object:
        """The underlying Qdrant client."""
        return self._client

    def resolve_collection_name(self, embedding_provider: BaseEmbeddingProvider) -> str:
        """Return the configured logical Qdrant alias name."""
        return self._collection_alias

    def _to_point_uuid(self, doc_id: str) -> str:
        """Deterministically convert a string document ID into a Qdrant-compatible UUIDv5."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"disuruhsuruh:{doc_id}"))

    def _get_alias_map(self) -> Dict[str, str]:
        """Return mapping of alias_name -> physical collection_name."""
        try:
            resp = self._client.get_aliases()
            aliases = getattr(resp, "aliases", []) or []
            return {
                str(a.alias_name): str(a.collection_name)
                for a in aliases
                if getattr(a, "alias_name", None) and getattr(a, "collection_name", None)
            }
        except Exception as e:
            raise VectorStoreError(f"Failed to inspect Qdrant aliases: {e}") from e

    def _get_physical_collection_names(self) -> set[str]:
        """Return set of physical collection names in Qdrant."""
        try:
            resp = self._client.get_collections()
            collections = getattr(resp, "collections", []) or []
            return {str(c.name) for c in collections if getattr(c, "name", None)}
        except Exception as e:
            raise VectorStoreError(f"Failed to inspect Qdrant physical collections: {e}") from e

    def _resolve_physical_target(self, collection_name: str) -> str:
        """Resolve logical alias to its physical collection, or return physical name unchanged."""
        if collection_name != self._collection_alias:
            return collection_name

        alias_map = self._get_alias_map()
        if collection_name not in alias_map:
            raise VectorStoreError(
                f"Logical Qdrant alias '{collection_name}' does not exist."
            )
        physical_target = alias_map[collection_name]
        physical_names = self._get_physical_collection_names()
        if physical_target not in physical_names:
            raise VectorStoreError(
                f"Logical Qdrant alias '{collection_name}' points to missing physical collection '{physical_target}'."
            )
        return physical_target

    def collection_exists(self, collection_name: str) -> bool:
        """Return True if the logical alias (and its physical target) or physical collection exists."""
        if collection_name == self._collection_alias:
            alias_map = self._get_alias_map()
            if collection_name not in alias_map:
                return False
            physical_target = alias_map[collection_name]
            physical_names = self._get_physical_collection_names()
            return physical_target in physical_names

        try:
            return bool(self._client.collection_exists(collection_name=collection_name))
        except Exception as e:
            raise VectorStoreError(
                f"Failed to inspect Qdrant collection '{collection_name}': {e}"
            ) from e

    def _extract_vector_params(self, collection_info_obj: object, collection_name: str) -> tuple[int, str]:
        """Extract (size, distance_str) from Qdrant collection info."""
        config = getattr(collection_info_obj, "config", None)
        params = getattr(config, "params", None)
        vectors = getattr(params, "vectors", None)

        if vectors is None:
            raise CollectionConfigurationError(
                f"Qdrant collection '{collection_name}' is missing vector configuration."
            )

        if isinstance(vectors, dict):
            if not vectors:
                raise CollectionConfigurationError(
                    f"Qdrant collection '{collection_name}' has empty vector configuration."
                )
            vectors = next(iter(vectors.values()))

        size = getattr(vectors, "size", None)
        distance = getattr(vectors, "distance", None)
        if size is None or distance is None:
            raise CollectionConfigurationError(
                f"Qdrant collection '{collection_name}' has incomplete vector parameters."
            )

        distance_str = getattr(distance, "value", str(distance)).strip().lower()
        return int(size), distance_str

    def _build_collection_info(
        self,
        collection_name: str,
        expected_dimensions: int,
    ) -> CollectionInfo:
        """Inspect and validate a Qdrant collection, returning CollectionInfo."""
        try:
            raw_info = self._client.get_collection(collection_name=collection_name)
        except Exception as e:
            raise VectorStoreError(
                f"Failed to access Qdrant collection '{collection_name}': {e}"
            ) from e

        size, distance_str = self._extract_vector_params(raw_info, collection_name)
        if distance_str != COSINE_DISTANCE_METRIC:
            raise CollectionConfigurationError(
                f"Collection '{collection_name}' has incompatible distance metric: "
                f"expected '{COSINE_DISTANCE_METRIC}', found '{distance_str}'."
            )
        if size != expected_dimensions:
            raise VectorDimensionMismatchError(
                f"Collection '{collection_name}' dimension mismatch: "
                f"expected {expected_dimensions}, but collection is configured for {size}."
            )

        points_count = getattr(raw_info, "points_count", None)
        if points_count is None:
            points_count = self.get_collection_count(collection_name)

        return CollectionInfo(
            name=collection_name,
            record_count=int(points_count),
            distance_metric=distance_str,
            metadata={
                "vector_size": size,
                "distance": distance_str,
            },
        )

    def ensure_collection(
        self,
        embedding_provider: BaseEmbeddingProvider,
        force_reset: bool = False,
    ) -> CollectionInfo:
        """Verify that the configured logical alias and its physical collection exist.

        Does not create physical collections or bind/mutate aliases automatically.
        """
        physical_names = self._get_physical_collection_names()
        alias_map = self._get_alias_map()

        if self._collection_alias in physical_names and self._collection_alias not in alias_map:
            raise VectorStoreError(
                f"Physical collection '{self._collection_alias}' conflicts with logical alias "
                f"'{self._collection_alias}'."
            )

        if self._collection_alias not in alias_map:
            raise VectorStoreError(
                f"Logical Qdrant alias '{self._collection_alias}' does not exist. "
                "Run '--force-reindex' to create a versioned physical collection and bind the alias."
            )

        physical_target = alias_map[self._collection_alias]
        if physical_target not in physical_names:
            raise VectorStoreError(
                f"Logical Qdrant alias '{self._collection_alias}' points to missing physical "
                f"collection '{physical_target}'."
            )

        info = self._build_collection_info(physical_target, embedding_provider.dimensions)
        return info.model_copy(update={"name": self._collection_alias})

    def validate_collection(
        self,
        collection_name: str,
        embedding_provider: BaseEmbeddingProvider,
    ) -> CollectionInfo:
        """Validate an existing Qdrant collection (or alias target) distance metric and dimensions."""
        resolved_target = self._resolve_physical_target(collection_name)
        info = self._build_collection_info(resolved_target, embedding_provider.dimensions)
        return info.model_copy(update={"name": collection_name})

    def get_collection_count(self, collection_name: str) -> int:
        """Return the exact number of points in the named Qdrant collection or alias target."""
        resolved_target = self._resolve_physical_target(collection_name)
        try:
            result = self._client.count(collection_name=resolved_target, exact=True)
            return int(getattr(result, "count", 0))
        except Exception as e:
            raise VectorStoreError(
                f"Failed to count records in Qdrant collection '{collection_name}': {e}"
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
        """Insert or update records with explicit embeddings in Qdrant."""
        from qdrant_client import models as qmodels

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

        if expected_dimensions is not None:
            for idx, vec in enumerate(embeddings):
                if len(vec) != expected_dimensions:
                    raise VectorDimensionMismatchError(
                        f"Embedding vector at index {idx} dimension mismatch: "
                        f"expected {expected_dimensions}, got {len(vec)}."
                    )

        points = []
        for idx, (doc_id, text, vec) in enumerate(zip(ids, documents, embeddings)):
            raw_meta = metadatas[idx] if metadatas is not None else {}
            cleaned_meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}
            points.append(
                qmodels.PointStruct(
                    id=self._to_point_uuid(str(doc_id)),
                    vector=list(vec),
                    payload={
                        "document_id": str(doc_id),
                        "document": str(text),
                        "metadata": cleaned_meta,
                    },
                )
            )

        try:
            self._client.upsert(
                collection_name=collection_name,
                points=points,
                wait=True,
            )
        except Exception as e:
            raise VectorStoreInsertionError(
                f"Failed to upsert records into Qdrant collection '{collection_name}': {e}"
            ) from e

    def query_similar(
        self,
        collection_name: str,
        query_embedding: List[float],
        top_k: int,
    ) -> List[VectorSearchMatch]:
        """Search for the top_k most similar documents in Qdrant."""
        try:
            response = self._client.query_points(
                collection_name=collection_name,
                query=list(query_embedding),
                limit=top_k,
                with_payload=True,
            )
        except Exception as e:
            raise VectorStoreError(f"Qdrant search query failed: {e}") from e

        points = getattr(response, "points", []) or []
        matches: List[VectorSearchMatch] = []
        for point in points:
            payload = getattr(point, "payload", None) or {}
            doc_id = str(payload.get("document_id") or getattr(point, "id", ""))
            text = str(payload.get("document") or "")
            raw_meta = payload.get("metadata")
            cleaned_meta = dict(raw_meta) if isinstance(raw_meta, dict) else {}

            similarity = round(float(getattr(point, "score", 0.0)), 6)
            cosine_distance = round(1.0 - similarity, 6)

            matches.append(
                VectorSearchMatch(
                    id=doc_id,
                    text=text,
                    metadata=cleaned_meta,
                    cosine_distance=cosine_distance,
                    similarity=similarity,
                )
            )

        matches.sort(key=lambda m: m.cosine_distance)
        return matches

    def cleanup_collection(self, collection_name: str) -> None:
        """Safely delete an inactive physical Qdrant collection if it exists.

        Never deletes an active alias or any physical collection bound to an alias.
        """
        try:
            alias_map = self._get_alias_map()
            if collection_name in alias_map:
                raise VectorStoreError(
                    f"Refusing to delete logical alias '{collection_name}' via cleanup_collection()."
                )
            if collection_name in alias_map.values():
                raise VectorStoreError(
                    f"Refusing to delete active physical collection '{collection_name}' bound to an alias."
                )

            if self._client.collection_exists(collection_name=collection_name):
                self._client.delete_collection(collection_name=collection_name)
        except VectorStoreError:
            raise
        except Exception as e:
            logger.warning("Failed to clean up Qdrant collection '%s': %s", collection_name, e)

    def is_staging_safe_to_cleanup(
        self,
        temp_collection_name: str,
        target_name: str,
    ) -> bool:
        """Return True only when reconciliation proves staging is inactive and previous target is intact."""
        if not temp_collection_name or temp_collection_name == target_name:
            return False
        try:
            alias_map = self._get_alias_map()
            physical_names = self._get_physical_collection_names()
        except Exception:
            return False

        if temp_collection_name in alias_map.values():
            return False

        current_target = alias_map.get(target_name)
        if not current_target or current_target == temp_collection_name:
            return False

        return current_target in physical_names

    def prepare_rebuild_collection(
        self,
        embedding_provider: BaseEmbeddingProvider,
        rebuild_tag: str,
    ) -> str:
        """Create a versioned physical staging collection in Qdrant and return its name."""
        from qdrant_client import models as qmodels

        base_name = generate_collection_name(
            provider_name=embedding_provider.provider_name,
            model_name=embedding_provider.model_name,
            dimensions=embedding_provider.dimensions,
        )
        temp_name = generate_temporary_collection_name(
            target_name=base_name,
            tag=rebuild_tag,
            purpose="v",
        )
        if temp_name == self._collection_alias:
            raise VectorStoreError(
                f"Generated physical collection name '{temp_name}' conflicts with logical alias."
            )

        if self._client.collection_exists(collection_name=temp_name):
            self.cleanup_collection(temp_name)

        try:
            self._client.create_collection(
                collection_name=temp_name,
                vectors_config=qmodels.VectorParams(
                    size=embedding_provider.dimensions,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            return temp_name
        except Exception as e:
            raise VectorStoreError(
                f"Failed to create Qdrant staging collection '{temp_name}': {e}"
            ) from e

    def _reconcile_promotion_failure(
        self,
        temp_collection_name: str,
        target_name: str,
        previous_target: Optional[str],
        embedding_provider: BaseEmbeddingProvider,
        promo_err: Exception,
    ) -> str:
        """Inspect Qdrant state after an exception during update_collection_aliases."""
        try:
            post_alias_map = self._get_alias_map()
            post_physical_names = self._get_physical_collection_names()
        except Exception as inspect_err:
            raise PromotionAmbiguousError(
                f"Ambiguous promotion outcome for alias '{target_name}' "
                f"(staging='{temp_collection_name}', previous_target='{previous_target}'): "
                f"promotion error={promo_err}; inspection error={inspect_err}"
            ) from promo_err

        current_target = post_alias_map.get(target_name)

        if current_target == temp_collection_name and temp_collection_name in post_physical_names:
            try:
                self._build_collection_info(temp_collection_name, embedding_provider.dimensions)
            except Exception as val_err:
                raise PromotionAmbiguousError(
                    f"Alias '{target_name}' switched to '{temp_collection_name}', "
                    f"but post-promotion validation failed (previous_target='{previous_target}'): {val_err}"
                ) from val_err
            return target_name

        if (
            previous_target is not None
            and current_target == previous_target
            and previous_target in post_physical_names
        ):
            raise PromotionNotAppliedError(
                f"Alias switch failed cleanly; '{target_name}' still points to '{previous_target}'. "
                f"Staging '{temp_collection_name}' is inactive: {promo_err}"
            ) from promo_err

        raise PromotionAmbiguousError(
            f"Ambiguous promotion outcome for alias '{target_name}' "
            f"(staging='{temp_collection_name}', previous_target='{previous_target}', "
            f"current_target='{current_target}'): {promo_err}"
        ) from promo_err

    def promote_rebuild_collection(
        self,
        temp_collection_name: str,
        target_name: str,
        embedding_provider: BaseEmbeddingProvider,
    ) -> str:
        """Promote a validated staging collection to target_name using an atomic Qdrant alias operation.

        Retains the previous physical collection after promotion for rollback.
        """
        from qdrant_client import models as qmodels

        self._build_collection_info(temp_collection_name, embedding_provider.dimensions)

        alias_map = self._get_alias_map()
        physical_names = self._get_physical_collection_names()

        if target_name in physical_names:
            raise VectorStoreError(
                f"Cannot promote to logical alias '{target_name}': a physical collection with "
                "that exact name already exists."
            )

        previous_target = alias_map.get(target_name)
        operations = []
        if previous_target is not None:
            operations.append(
                qmodels.DeleteAliasOperation(
                    delete_alias=qmodels.DeleteAlias(alias_name=target_name)
                )
            )
        operations.append(
            qmodels.CreateAliasOperation(
                create_alias=qmodels.CreateAlias(
                    collection_name=temp_collection_name,
                    alias_name=target_name,
                )
            )
        )

        try:
            self._client.update_collection_aliases(change_aliases_operations=operations)
            return target_name
        except Exception as promo_err:
            return self._reconcile_promotion_failure(
                temp_collection_name=temp_collection_name,
                target_name=target_name,
                previous_target=previous_target,
                embedding_provider=embedding_provider,
                promo_err=promo_err,
            )
