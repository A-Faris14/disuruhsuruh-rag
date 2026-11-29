"""Terminal output formatting utilities for the Disuruhsuruh RAG CLI."""

from typing import List, Optional
from disuruhsuruh_rag.rag.models import SourceReference


def format_welcome_banner(
    show_sources: bool = False,
    provider_name: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """Format the interactive welcome banner in natural Indonesian."""
    header = "=" * 62
    sub = "-" * 62
    info_lines = []
    if provider_name and model_name:
        info_lines.append(f" Provider: {provider_name.upper()} | Model: {model_name}")

    sources_status = "AKTIF" if show_sources else "NONAKTIF"
    info_lines.append(f" Tampilan Sumber Referensi: {sources_status} (ubah dengan /sources)")

    info_block = "\n".join(info_lines)

    return (
        f"{header}\n"
        f"   Disuruhsuruh RAG Chatbot - Layanan Pelanggan UMKM\n"
        f"{header}\n"
        f"Selamat datang! Saya adalah asisten informasi resmi UMKM Disuruhsuruh.\n"
        f"Silakan tanyakan seputar layanan Antar Barang, Titip Beli, dan Bersih-Bersih.\n\n"
        f"Perintah bantuan:\n"
        f"  /exit atau /quit : Mengakhiri sesi obrolan\n"
        f"  /sources        : Mengaktifkan/menonaktifkan tampilan sumber referensi\n"
        f"  /help           : Menampilkan panduan bantuan\n"
        f"{sub}\n"
        f"{info_block}\n"
        f"{sub}"
    )


def format_answer(answer: str) -> str:
    """Format chatbot answer for terminal output."""
    clean_text = answer.strip() if answer else "(Tidak ada jawaban yang dihasilkan)"
    return f"\nDisuruhsuruh >\n{clean_text}\n"


def format_sources(sources: List[SourceReference]) -> str:
    """Format source references into readable bullet points."""
    if not sources:
        return "Sumber Referensi: (Tidak ada dokumen referensi spesifik yang digunakan)\n"

    lines = ["\nSumber Referensi:"]
    for src in sources:
        sim_str = f"{src.similarity:.2f}" if src.similarity is not None else "N/A"
        lines.append(
            f"  - [{src.document_id}] Kategori: {src.category} | "
            f"Skor Kesamaan: {sim_str} | Peringkat: #{src.rank}"
        )
    lines.append("")
    return "\n".join(lines)


def format_error(message: str) -> str:
    """Format error messages without raw stack traces."""
    return f"\n[Pemberitahuan] {message.strip()}\n"


def format_goodbye() -> str:
    """Format exit message."""
    return "\nTerima kasih telah menghubungi Disuruhsuruh. Sampai jumpa!\n"
