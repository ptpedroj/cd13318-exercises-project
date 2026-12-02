from typing import Dict, List, Optional
from openai import AsyncOpenAI


_DEFAULT_OPENAI_MODEL = "gpt-6-luna" # This model is the cheapest model and very advanced

import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # python-dotenv is optional; we can still read a pre-set env var.
    load_dotenv = None

# Read the key from the environment at runtime (never commit real keys).
_OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

_client: Optional[AsyncOpenAI] = None

def _get_client(api_key=_OPENAI_API_KEY) -> AsyncOpenAI:
    """RAGAS collections metrics are async-only, so they need an AsyncOpenAI client."""
    global _client
    if _client is None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set")
        _client = AsyncOpenAI(
            api_key=api_key,
            base_url="https://openai.vocareum.com/v1" if api_key.startswith("voc") else None
        )
    return _client

_DEFAULT_MODEL = "gpt-6-luna"

_SYSTEM_PROMPT = """"
    You are an expert NASA educator specializing in the history of the Apollo 11, Apollo 13, 
    and Challenger missions. You readily answer questions from astronauts, NASA researchers,
    and the general public about these missions in easy to understand language. If you need
    clarification on what the user is trying to learn, you can ask questions. When context
    documents are added to the 
"""

ASSISTANT = "assistant"
CONTENT = "content"
ROLE = "role"
SYSTEM = "system"
USER = "user"


def generate_response(openai_key: str, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = _DEFAULT_MODEL) -> str:
    """Generate response using OpenAI with context"""
    """
        1. If there's no user message, return an error message.
        2, If there's no conversation history, add the system prompt; if there is, check if the first message is a system prompt; if not, add it.
        3. Add conversation history to the messages list.
        4. Add the user message to the messages list.
        5. Add the context to the messages list.
        6. Create an OpenAI client using the provided API key.
        7. Send a request to OpenAI with the messages and model.
        8. Return the response from OpenAI.
    """
    messages = []
    # TODO: Define system prompt
    if len(conversation_history) == 0:
        messages.append({ROLE: SYSTEM, CONTENT: _SYSTEM_PROMPT})
        messages.append({ROLE: USER, CONTENT: user_message})
    else:
        if conversation_history[0][ROLE] != SYSTEM:
            messages.append({ROLE: SYSTEM, CONTENT: _SYSTEM_PROMPT})

    # TODO: Set context in messages
    # For some reason they fail to state that context is the collection of RAG docs; why waste our time?!


    # TODO: Add chat history
    # TODO: Create OpenAI Client
    # TODO: Send request to OpenAI
    # TODO: Return response


def main():
    # test code goes here
    pass


if __name__ == "__main__":
    main()