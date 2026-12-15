from langchain_anthropic import ChatAnthropic

from rakshak_edge.config import settings


def get_llm(model: str | None = None, **kwargs) -> ChatAnthropic:
    """Create a configured ChatAnthropic instance.

    Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
    No temperature: current Claude models reject sampling params with a 400.

    Args:
        model: Override the model name from config (default: config's llm.model).
        **kwargs: Extra ChatAnthropic arguments (e.g. betas, model_kwargs).
    """
    return ChatAnthropic(
        model=model or settings["llm"]["model"], max_tokens=16000, **kwargs
    )
