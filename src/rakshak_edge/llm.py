from langchain_anthropic import ChatAnthropic


def get_llm(model: str, **kwargs) -> ChatAnthropic:
    """Create a configured ChatAnthropic instance.

    Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
    No temperature: current Claude models reject sampling params with a 400.

    Args:
        model: Claude model name (each node sets its own in configs/base.yaml).
        **kwargs: Extra ChatAnthropic arguments (e.g. betas, model_kwargs).
    """
    return ChatAnthropic(model=model, max_tokens=16000, **kwargs)
