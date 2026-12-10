"""Command Line Interface entrypoint for Disuruhsuruh RAG Chatbot."""

import argparse
import logging
import sys
from typing import List, Optional

from disuruhsuruh_rag.cli.app import CLIApp
from disuruhsuruh_rag.cli.formatter import format_error
from disuruhsuruh_rag.config.settings import get_settings
from disuruhsuruh_rag.embeddings.models import EmbeddingConfigurationError
from disuruhsuruh_rag.indexing.pipeline import index_knowledge_base
from disuruhsuruh_rag.llm.exceptions import LLMConfigurationError
from disuruhsuruh_rag.service.exceptions import CollectionNotIndexedError
from disuruhsuruh_rag.service.initialization import initialize_rag_pipeline

logger = logging.getLogger("disuruhsuruh_rag.cli")


def create_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="disuruhsuruh-rag",
        description="Disuruhsuruh RAG Chatbot - Asisten Informasi Layanan Pelanggan UMKM",
    )

    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Pertanyaan satu kali (one-shot query). Jika dikosongkan, masuk ke mode interaktif.",
    )
    parser.add_argument(
        "-q",
        "--query",
        dest="query_opt",
        default=None,
        help="Pertanyaan satu kali (alternatif menggunakan opsi flag).",
    )
    parser.add_argument(
        "-s",
        "--show-sources",
        action="store_true",
        default=False,
        help="Tampilkan rincian dokumen referensi FAQ yang mendasari jawaban.",
    )
    parser.add_argument(
        "--index",
        action="store_true",
        default=False,
        help="Jalankan pengindeksan pangkalan pengetahuan FAQ ke ChromaDB.",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        default=False,
        help="Lakukan pengindeksan ulang secara aman (membangun ulang koleksi).",
    )
    parser.add_argument(
        "--kb-format",
        choices=["faq", "document"],
        default=None,
        help="Format pangkalan pengetahuan ('faq' atau 'document'). Default mengikuti Settings.",
    )
    parser.add_argument(
        "--kb-path",
        action="append",
        default=None,
        help=(
            "Path file JSON pangkalan pengetahuan opsional untuk menimpa Settings. "
            "Dapat diulang beberapa kali untuk format 'document'."
        ),
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Tampilkan log debug terperinci.",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI execution entrypoint.

    Args:
        argv: Optional list of argument strings. Defaults to sys.argv[1:].

    Returns:
        Exit code: 0 on success, non-zero on error.
    """
    parser = create_parser()
    args = parser.parse_args(argv if argv is not None else sys.argv[1:])

    # Configure logging
    log_level = logging.DEBUG if args.debug else logging.WARNING
    logging.basicConfig(level=log_level, format="%(levelname)s: %(message)s")

    # 1. Explicit Indexing Operation
    if args.index or args.force_reindex:
        try:
            print("\nMemulai pengindeksan pangkalan pengetahuan FAQ ke ChromaDB...")
            index_kwargs = {"force_reindex": args.force_reindex}
            if args.kb_format is not None:
                index_kwargs["kb_format"] = args.kb_format
            if args.kb_path is not None:
                if len(args.kb_path) == 1:
                    index_kwargs["knowledge_base_path"] = args.kb_path[0]
                else:
                    index_kwargs["knowledge_base_paths"] = args.kb_path
            result = index_knowledge_base(**index_kwargs)
            print(
                f"[SUKSES] Pengindeksan berhasil!\n"
                f"  Koleksi       : {result.collection_name}\n"
                f"  Jumlah Dokumen: {result.indexed_records_count}\n"
                f"  Penyedia Embed: {result.embedding_provider} ({result.embedding_model})\n"
                f"  Durasi        : {result.duration_seconds:.2f} detik\n"
            )
            return 0
        except Exception as e:
            logger.error("Indexing failed: %s", e)
            print(format_error(f"Pengindeksan gagal: {e}"), file=sys.stderr)
            return 1

    # 2. Initialize RAG Pipeline (without automatic indexing)
    try:
        pipeline = initialize_rag_pipeline(check_collection=True)
    except CollectionNotIndexedError as e:
        print(format_error(str(e)), file=sys.stderr)
        return 1
    except (EmbeddingConfigurationError, LLMConfigurationError) as e:
        print(format_error(f"Kesalahan Konfigurasi: {e}"), file=sys.stderr)
        return 1
    except Exception as e:
        logger.error("Initialization failed: %s", e)
        print(format_error(f"Gagal menginisialisasi sistem: {e}"), file=sys.stderr)
        return 1

    # 3. Resolve Query & Interaction Mode
    query_text = args.query_opt or args.query
    app = CLIApp(pipeline=pipeline, show_sources=args.show_sources)

    if query_text:
        return app.run_one_shot(query=query_text)
    else:
        return app.run_interactive()


if __name__ == "__main__":
    sys.exit(main())
