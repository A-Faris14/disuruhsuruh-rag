"""FastAPI application factory and ASGI entrypoint for Disuruhsuruh RAG API v1."""

from fastapi import FastAPI

from disuruhsuruh_rag import __version__
from disuruhsuruh_rag.api.exceptions import register_exception_handlers
from disuruhsuruh_rag.api.lifespan import lifespan
from disuruhsuruh_rag.api.routers import chat_router, health_router


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    application = FastAPI(
        title="Disuruhsuruh RAG Chatbot API",
        version=__version__,
        lifespan=lifespan,
    )
    register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(chat_router)
    return application


app = create_app()
