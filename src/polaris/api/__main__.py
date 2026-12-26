from __future__ import annotations

import logging
import sys

from polaris.api.app import Server, create_app
from polaris.config import load_api_settings, load_log_settings, load_settings
from polaris.context.compaction import ContextLimits
from polaris.core.loop import AgentLoop
from polaris.ext.mcp_host.host import load_host
from polaris.ext.skills import load_skills
from polaris.model.embedding import (
    EmbeddingGateway,
    OpenAICompatEmbedder,
    connect_cache,
    load_embedding_config,
)
from polaris.model.gateway import ModelGateway
from polaris.model.ollama import OllamaEmbedder, ollama_client, ollama_problem
from polaris.model.openai_compat import OpenAICompatProvider, load_provider_config
from polaris.observability import export, logs
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import ToolRegistry
from polaris.tools.sandbox import Sandbox

logger = logging.getLogger(__name__)


def main() -> int:
    try:
        settings = load_api_settings()
        provider_config = load_provider_config(settings.provider)
        embedding_config = load_embedding_config()
        log_settings = load_log_settings()
        export_traces = export.configured()
    except ValueError as error:
        print(f"polaris: {error}", file=sys.stderr)
        return 2
    logs.configure(log_settings.format, log_settings.level)
    try:
        mcp = load_host(settings.mcp_config) if settings.mcp_config.exists() else None
    except ValueError as error:
        print(f"polaris: {error}", file=sys.stderr)
        return 2
    for config in (provider_config, embedding_config):
        if config and config.name == "ollama":
            url = config.base_url.removesuffix("/v1")
            if problem := ollama_problem(url, config.model):
                logger.warning(problem)  # start all the same
    stop_export = export.start() if export_traces else None

    local = provider_config.name == "ollama"
    provider = OpenAICompatProvider(
        provider_config,
        http_client=ollama_client(provider_config.timeout_s) if local else None,
    )
    embedder: OllamaEmbedder | OpenAICompatEmbedder | None = None
    cache = embeddings = None
    if embedding_config:
        if embedding_config.name == "ollama":
            embedder = OllamaEmbedder(embedding_config)
        else:
            embedder = OpenAICompatEmbedder(embedding_config)
        cache = connect_cache(load_settings().redis_url)
        embeddings = EmbeddingGateway(embedder, cache)

    async def stop() -> None:
        try:
            await provider.aclose()
            if embedder and cache:
                await embedder.aclose()
                await cache.aclose()
        finally:
            if stop_export:
                await stop_export()

    # The service adds the built-in tools.
    loop = AgentLoop(
        ModelGateway(provider),
        ToolExecutor(ToolRegistry()),
        limits=ContextLimits(settings.context_tokens),
    )
    app = create_app(
        load_settings().database_url,
        loop,
        settings.tokens,
        approval_ttl=settings.approval_ttl,
        embeddings=embeddings,
        skills=load_skills(settings.skills_dir),
        mcp=mcp,
        sandbox=Sandbox(),  # without Docker the tool says that it is not available
        on_stop=stop,
    )
    Server(app, settings.host, settings.port).run()  # exits with 3 if the app cannot start
    return 0


if __name__ == "__main__":
    sys.exit(main())
