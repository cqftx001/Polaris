"""From a configuration to a client, for the server and the evaluations."""

from __future__ import annotations

from polaris.model.embedding import OpenAICompatEmbedder
from polaris.model.ollama import OllamaEmbedder, ollama_client
from polaris.model.openai_compat import OpenAICompatProvider, ProviderConfig


def provider_for(config: ProviderConfig) -> OpenAICompatProvider:
    local = config.name == "ollama"
    client = ollama_client(config.timeout_s) if local else None
    return OpenAICompatProvider(config, http_client=client)


def embedder_for(config: ProviderConfig) -> OllamaEmbedder | OpenAICompatEmbedder:
    return OllamaEmbedder(config) if config.name == "ollama" else OpenAICompatEmbedder(config)
