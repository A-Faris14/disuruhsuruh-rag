"""Interactive session and one-shot execution logic for the Disuruhsuruh RAG CLI."""

import logging
import sys
from typing import Optional

from disuruhsuruh_rag.cli.formatter import (
    format_answer,
    format_error,
    format_goodbye,
    format_sources,
    format_welcome_banner,
)
from disuruhsuruh_rag.rag.exceptions import (
    RAGEmptyResponseError,
    RAGGenerationError,
    RAGInvalidQueryError,
    RAGPromptError,
    RAGRetrievalError,
    RAGUnavailableError,
)
from disuruhsuruh_rag.rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

EXIT_COMMANDS = {"/exit", "/quit"}
SOURCES_COMMANDS = {"/sources", "/source"}
HELP_COMMANDS = {"/help", "/bantuan", "/h"}


class CLIApp:
    """Command Line Interface application runner for Disuruhsuruh RAG."""

    def __init__(
        self,
        pipeline: RAGPipeline,
        show_sources: bool = False,
    ):
        self.pipeline = pipeline
        self.show_sources = show_sources

    def run_interactive(self) -> int:
        """Run interactive conversational session in terminal until user exits.

        Returns:
            Exit code (0 for clean exit).
        """
        provider_name = self.pipeline.llm_provider.provider_name
        model_name = self.pipeline.llm_provider.model_name

        print(
            format_welcome_banner(
                show_sources=self.show_sources,
                provider_name=provider_name,
                model_name=model_name,
            )
        )

        while True:
            try:
                user_input = input("\nPertanyaan > ").strip()
            except (KeyboardInterrupt, EOFError):
                print(format_goodbye())
                return 0

            if not user_input:
                continue

            lower_cmd = user_input.lower()
            if lower_cmd in EXIT_COMMANDS:
                print(format_goodbye())
                return 0

            if lower_cmd in SOURCES_COMMANDS:
                self.show_sources = not self.show_sources
                status_str = "AKTIF" if self.show_sources else "NONAKTIF"
                print(f"[Tampilan sumber referensi: {status_str}]")
                continue

            if lower_cmd in HELP_COMMANDS:
                print("\nPerintah yang tersedia:")
                print("  /exit, /quit : Keluar dari sesi obrolan")
                print("  /sources     : Aktifkan/nonaktifkan rincian sumber FAQ")
                print("  /help        : Tampilkan bantuan ini")
                continue

            try:
                response = self.pipeline.answer(query=user_input)
                print(format_answer(response.answer))
                if self.show_sources:
                    print(format_sources(response.sources))
            except RAGInvalidQueryError as e:
                print(format_error(f"Pertanyaan tidak valid: {e}"))
            except RAGRetrievalError as e:
                print(format_error(f"Kendala pencarian dokumen referensi: {e}"))
            except RAGUnavailableError:
                print(
                    format_error(
                        "Layanan AI sedang mengalami kendala sementara (kapasitas penuh / overload). Silakan coba beberapa saat lagi."
                    )
                )
            except RAGGenerationError as e:
                print(format_error(f"Kendala pembuatan jawaban AI: {e}"))
            except RAGEmptyResponseError as e:
                print(format_error(f"Jawaban kosong: {e}"))
            except Exception as e:
                logger.error("Unexpected error during interactive chat: %s", e)
                print(format_error(f"Terjadi kendala operasional: {e}"))

    def run_one_shot(self, query: str) -> int:
        """Process a single question directly and return exit code.

        Args:
            query: The customer question to answer.

        Returns:
            Exit code: 0 on success, 1 on error.
        """
        clean_query = query.strip()
        if not clean_query:
            print(format_error("Pertanyaan tidak boleh kosong."), file=sys.stderr)
            return 1

        try:
            response = self.pipeline.answer(query=clean_query)
            print(format_answer(response.answer))
            if self.show_sources:
                print(format_sources(response.sources))
            return 0
        except RAGInvalidQueryError as e:
            print(format_error(f"Pertanyaan tidak valid: {e}"), file=sys.stderr)
            return 1
        except RAGRetrievalError as e:
            print(format_error(f"Kendala pencarian dokumen: {e}"), file=sys.stderr)
            return 1
        except RAGUnavailableError:
            print(
                format_error(
                    "Layanan AI sedang mengalami kendala sementara (kapasitas penuh / overload). Silakan coba beberapa saat lagi."
                ),
                file=sys.stderr,
            )
            return 1
        except RAGGenerationError as e:
            print(format_error(f"Kendala pembuatan jawaban AI: {e}"), file=sys.stderr)
            return 1
        except Exception as e:
            logger.error("Unexpected error during one-shot query: %s", e)
            print(format_error(f"Terjadi kesalahan operasional: {e}"), file=sys.stderr)
            return 1
