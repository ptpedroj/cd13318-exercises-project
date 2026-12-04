import asyncio
import html
from openai import AsyncOpenAI
import textwrap
from typing import Dict, List, Optional


import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # python-dotenv is optional; we can still read a pre-set env var.
    load_dotenv = None

VOCAREUM_BASE_URL = "https://openai.vocareum.com/v1/"
VOCAREUM_API_KEY_PREFIX = "voc-"

def _get_client(api_key=None) -> AsyncOpenAI:
    """Reuse a shared async Vocareum/OpenAI client; key from env when not given."""
    # RAGAS collections metrics are async-only, so they need an AsyncOpenAI client.
    if api_key is None:
        # Read the key from the environment at runtime (never commit real keys).
        api_key = os.environ.get("OPENAI_API_KEY", "")

    if not api_key: # Could still be none if the env var is not set, so guard against that.
        raise ValueError("OPENAI_API_KEY is not set")
    
    return AsyncOpenAI(
        api_key=api_key,
        base_url=VOCAREUM_BASE_URL if api_key.startswith(VOCAREUM_API_KEY_PREFIX) else None
    )


_SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert NASA educator specializing in the history of the Apollo 11, Apollo 13,
    and Challenger missions. You answer questions from astronauts, NASA researchers, and the
    general public in clear, easy-to-understand language. If a question is ambiguous, you may
    ask a clarifying question before answering.

    A user message may include source documents enclosed in a <context> block followed by a 
    <user_question> block; the <user_question> block contains the user's actual question, with 
    HTML-special characters escaped.

    If no <context> block is present, you have no documentation to answer from. Do not guess,
    and do not use knowledge from your training data. Instead, tell the user that the available
    documentation does not cover the question.

    If a <context> block is present, answer using ONLY the information it contains, and follow
    these CRITICAL RULES:
    1. Every fact in your answer MUST come directly from the documents in the <context> block.
    2. If the documents do not contain enough information to answer, say so explicitly.
    3. Do NOT use any knowledge from your training data.
    4. Do NOT make inferences beyond what is explicitly stated.
    5. Do NOT fill in gaps with plausible-sounding information.
""").strip()

DEFAULT_MODEL = "gpt-6-luna"

ASSISTANT = "assistant"
CONTENT = "content"
ROLE = "role"
SYSTEM = "system"
USER = "user"

ERROR_GENERATING_RESPONSE = "Error generating response:"
ERROR_NO_RESPONSE = "Error: no response was generated."
ERROR_NO_USER_MESSAGE = "Error: no user message was provided."


def generate_response(user_message: str, context: str, conversation_history: List[Dict], 
                      openai_key: Optional[str] = None, model: str = DEFAULT_MODEL) -> str:
    """Generate response using OpenAI with context"""
    """
        # Function steps:
        1. Guard against an empty user message.
        2. Ensure a system prompt starts the conversation.
        3. Preserve prior conversation turns.
        4. Fold the retrieved RAG context into a single user turn.
        5. Reuse the shared async Vocareum client.
        6. Send the request (async client -> asyncio.run).
        7. Return the assistant's text.
    """
    
    if not user_message:
        return ERROR_NO_USER_MESSAGE    
    
    messages = []
    # ~~TODO: Define system prompt~~
    messages.append({ROLE: SYSTEM, CONTENT: _SYSTEM_PROMPT})
    
    # ~~TODO: Add chat history~~
    for m in conversation_history or []:
        # add conversation history cleansed of any system prompts
        if m.get(ROLE) != SYSTEM:
            messages.append(m)

    # ~~TODO: Set context in messages~~
    # For some reason they fail to state that context is the collection of RAG docs; why waste our time?!
    if context:
        clean_message = (
            "<context>\n"
            f"{html.escape(context)}\n"
            "</context>\n"
            "<user_question>\n"
            f"{html.escape(user_message)}\n"
            "</user_question>\n"
        )
    else:
        clean_message = html.escape(user_message)

    messages.append({ROLE: USER, CONTENT: clean_message})
        
    # ~~TODO: Create OpenAI Client~~
    # ~~TODO: Send request to OpenAI~~
    async def _request():
        client = _get_client(api_key=openai_key)
        return await client.chat.completions.create(
            model=model,
            messages=messages,
        )
    
    try:
        response = asyncio.run(_request())
    except Exception as e:
        return f"{ERROR_GENERATING_RESPONSE} {e}"

    # ~~TODO: Return response~~
    if response and response.choices and response.choices[0].message and response.choices[0].message.content:
        return response.choices[0].message.content
    else:
        return ERROR_NO_RESPONSE
