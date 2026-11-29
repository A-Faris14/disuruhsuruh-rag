"""Command Line Interface package for Disuruhsuruh RAG Chatbot."""

from disuruhsuruh_rag.cli.app import CLIApp
from disuruhsuruh_rag.cli.exceptions import CLIError, CollectionNotIndexedError
from disuruhsuruh_rag.cli.formatter import (
    format_answer,
    format_error,
    format_goodbye,
    format_sources,
    format_welcome_banner,
)
from disuruhsuruh_rag.cli.initialization import (
    initialize_rag_pipeline,
    verify_knowledge_base_indexed,
)
from disuruhsuruh_rag.cli.main import main

__all__ = [
    "CLIApp",
    "CLIError",
    "CollectionNotIndexedError",
    "format_answer",
    "format_error",
    "format_goodbye",
    "format_sources",
    "format_welcome_banner",
    "initialize_rag_pipeline",
    "verify_knowledge_base_indexed",
    "main",
]
