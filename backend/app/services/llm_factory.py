"""Factory Pattern for creating LLM and Embedding clients (Gemini / OpenAI)."""

from dataclasses import dataclass
from typing import Literal

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.core.config import Settings

ProviderName = Literal["gemini", "openai"]


class ProviderConfigurationError(ValueError):
    """Raised when the selected LLM provider lacks valid credentials."""


@dataclass(frozen=True)
class ProviderBundle:
    """Bundled chat model, embedding model, and provider metadata."""

    provider: ProviderName
    chat_model_name: str
    embedding_model_name: str
    llm: BaseChatModel
    embeddings: Embeddings


class LLMFactory:
    """Instantiates LangChain chat and embedding models by provider name."""

    @staticmethod
    def resolve_provider(
        settings: Settings,
        override: ProviderName | None = None,
    ) -> ProviderName:
        return override or settings.llm_provider

    @classmethod
    def create_chat_model(
        cls,
        settings: Settings,
        provider_override: ProviderName | None = None,
        streaming: bool = False,
    ) -> tuple[BaseChatModel, ProviderName, str]:
        provider = cls.resolve_provider(settings, provider_override)

        if provider == "gemini":
            if not settings.google_api_key or settings.google_api_key.startswith("your-"):
                raise ProviderConfigurationError(
                    "GOOGLE_API_KEY is not configured. Set it in backend/.env."
                )
            llm = ChatGoogleGenerativeAI(
                model=settings.gemini_chat_model,
                google_api_key=settings.google_api_key,
                temperature=settings.llm_temperature,
                streaming=streaming,
            )
            return llm, "gemini", settings.gemini_chat_model

        if provider == "openai":
            if not settings.openai_api_key or settings.openai_api_key.startswith("your-"):
                raise ProviderConfigurationError(
                    "OPENAI_API_KEY is not configured. Set it in backend/.env."
                )
            llm = ChatOpenAI(
                model=settings.openai_chat_model,
                api_key=settings.openai_api_key,
                temperature=settings.llm_temperature,
                streaming=streaming,
            )
            return llm, "openai", settings.openai_chat_model

        raise ProviderConfigurationError(f"Unsupported provider: {provider}")

    @classmethod
    def create_embeddings(
        cls,
        settings: Settings,
        provider_override: ProviderName | None = None,
    ) -> tuple[Embeddings, ProviderName, str]:
        provider = cls.resolve_provider(settings, provider_override)

        if provider == "gemini":
            if not settings.google_api_key or settings.google_api_key.startswith("your-"):
                raise ProviderConfigurationError(
                    "GOOGLE_API_KEY is not configured for embeddings."
                )
            embeddings = GoogleGenerativeAIEmbeddings(
                model=settings.gemini_embedding_model,
                google_api_key=settings.google_api_key,
            )
            return embeddings, "gemini", settings.gemini_embedding_model

        if provider == "openai":
            if not settings.openai_api_key or settings.openai_api_key.startswith("your-"):
                raise ProviderConfigurationError(
                    "OPENAI_API_KEY is not configured for embeddings."
                )
            embeddings = OpenAIEmbeddings(
                model=settings.openai_embedding_model,
                api_key=settings.openai_api_key,
            )
            return embeddings, "openai", settings.openai_embedding_model

        raise ProviderConfigurationError(f"Unsupported provider: {provider}")
