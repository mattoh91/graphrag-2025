"""Router agent for intent classification."""

import logfire
from pydantic import BaseModel
from pydantic_ai import Agent

from ..config import get_config


class IntentClassification(BaseModel):
    """Classification result from router agent."""

    intent: str  # "chat" | "search"
    response: str | None = None  # Direct response for chat intent


# Lazy-initialized router agent (created on first use, after .env loaded)
_router_agent: Agent | None = None


def _get_router_agent() -> Agent:
    """Get or create the router agent."""
    global _router_agent
    if _router_agent is None:
        config = get_config()
        _router_agent = Agent(
            f"openrouter:{config.router_model}",
            output_type=IntentClassification,
            system_prompt="""Classify the user's intent:

- "chat": Greetings, thanks, small talk, or questions about yourself
  → Provide a friendly direct response in the 'response' field

- "search": Questions requiring knowledge lookup (who, what, when, where, why, how)
  → Leave 'response' as null, the search agent will handle it

Examples:
- "hi" → chat, response: "Hello! How can I help you today?"
- "hello there" → chat, response: "Hi there! What would you like to know?"
- "what is monocore?" → search, response: null
- "thanks!" → chat, response: "You're welcome! Let me know if you have more questions."
- "who is alice johnson?" → search, response: null
- "what can you help me with?" → chat, response: "I can help you search our knowledge base. Ask me about people, products, or any information in our documents!"
- "bye" → chat, response: "Goodbye! Have a great day!"
""",
        )
    return _router_agent


async def classify_intent(question: str) -> IntentClassification:
    """Classify user intent to route to appropriate handler.

    Args:
        question: User's input

    Returns:
        IntentClassification with intent type and optional direct response
    """
    with logfire.span("classify_intent", question=question):
        router = _get_router_agent()
        result = await router.run(question)
        logfire.info(f"Intent: {result.output.intent}")
        return result.output
