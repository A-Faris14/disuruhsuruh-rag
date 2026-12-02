"""API v1 routers."""

from disuruhsuruh_rag.api.routers.chat import router as chat_router
from disuruhsuruh_rag.api.routers.health import router as health_router

__all__ = ["chat_router", "health_router"]
