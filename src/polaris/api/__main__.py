from __future__ import annotations

import asyncio
import logging
import signal
import sys

from fastapi import FastAPI

from polaris.api.app import Server, create_app
from polaris.config import load_api_settings, load_log_settings, load_settings
from polaris.context.compaction import ContextLimits
from polaris.core.loop import AgentLoop
from polaris.core.quota import QuotaOptions
from polaris.core.scheduler import PoolOptions
from polaris.ext.mcp_host.host import load_host
from polaris.ext.skills import load_skills
from polaris.memory.curator import MemoryOptions
from polaris.model.connect import embedder_for, provider_for
from polaris.model.embedding import (
    EmbeddingGateway,
    connect_cache,
    load_embedding_config,
)
from polaris.model.gateway import ModelGateway
from polaris.model.ollama import ollama_problem
from polaris.model.openai_compat import load_provider_config
from polaris.observability import export, logs
from polaris.rag.refine import Refinements
from polaris.skills.learner import SkillOptions
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import ToolRegistry
from polaris.tools.sandbox import Sandbox
from polaris.workflow.definition import load_workflows

logger = logging.getLogger(__name__)


async def _consume(app: FastAPI) -> None:
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    assert task is not None
    stopping = False

    def stop() -> None:
        nonlocal stopping
        if not stopping:
            stopping = True
            task.cancel()

    signals = (signal.SIGTERM, signal.SIGINT)
    for sig in signals:
        loop.add_signal_handler(sig, stop)
    try:
        async with app.router.lifespan_context(app):
            await app.state.service.wait_for_worker()
    except asyncio.CancelledError:
        if not stopping:
            raise
    finally:
        for sig in signals:
            loop.remove_signal_handler(sig)


def main() -> int:
    try:
        refinements = Refinements.configured()
        pool = PoolOptions.configured()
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
        path = settings.workflows_config
        workflows = load_workflows(path) if path.exists() else []
    except ValueError as error:
        print(f"polaris: {error}", file=sys.stderr)
        return 2
    for config in (provider_config, embedding_config):
        if config and config.name == "ollama":
            url = config.base_url.removesuffix("/v1")
            if problem := ollama_problem(url, config.model):
                logger.warning(problem)  # start all the same
    stop_export = export.start() if export_traces else None

    provider = provider_for(provider_config)
    embedder = cache = embeddings = None
    if embedding_config:
        embedder = embedder_for(embedding_config)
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
        pricing=settings.pricing,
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
        memory=MemoryOptions(settings.timezone) if settings.memory else None,
        workflows=workflows,
        quota=QuotaOptions(settings.daily_tokens, settings.timezone, settings.output_tokens),
        skill_learning=SkillOptions() if settings.skill_learning else None,
        agents=settings.agents,
        local_time=(lambda at: at.astimezone(settings.timezone)) if settings.agents else None,
        refinements=refinements,
        pool=pool,
        on_stop=stop,
    )
    if pool and pool.role == "worker":
        asyncio.run(_consume(app))
        return 0
    server = Server(app, settings.host, settings.port)
    server.run()
    return int(pool is not None and server.coordinator_failed)


if __name__ == "__main__":
    sys.exit(main())
