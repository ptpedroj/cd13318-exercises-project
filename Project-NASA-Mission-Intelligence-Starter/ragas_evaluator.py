#from ragas.llms import LangchainLLMWrapper
#from ragas.embeddings import LangchainEmbeddingsWrapper
#from langchain_openai import ChatOpenAI
#from langchain_openai import OpenAIEmbeddings
from typing import Dict, List, Optional

from constants import DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL
from llm_client import get_client

# RAGAS imports
#try:
#    from ragas import SingleTurnSample
#    from ragas.metrics import BleuScore, NonLLMContextPrecisionWithReference, ResponseRelevancy, Faithfulness, RougeScore
#    from ragas import evaluate
#    RAGAS_AVAILABLE = True
#except ImportError:
#    RAGAS_AVAILABLE = False
try:
    from ragas.llms import llm_factory
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextRelevance,
        Faithfulness,
    )
    _RAGAS_AVAILABLE = True
except ImportError:
    _RAGAS_AVAILABLE = False

_llm = None
_embeddings = None


_KEY_RESPONSE = "response"
_KEY_RETRIEVED_CONTEXTS = "retrieved_contexts"
_KEY_USER_INPUT = "user_input"


def _get_evaluators():
    """Wire the shared async OpenAI client into RAGAS once per process"""
    global _llm, _embeddings
    if _llm is None:
        client = get_client()
        _llm = llm_factory(model=DEFAULT_MODEL, client=client)
        _embeddings = OpenAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL, client=client)

    return _llm, _embeddings


def evaluate_response_quality(question: str, answer: str, contexts: List[str]) -> Dict[str, float]:
    """Evaluate response quality using RAGAS metrics"""
    if not _RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}
    
    # ~~TODO: Create evaluator LLM with model gpt-3.5-turbo (gpt-3.5-turbo is no longer available)~~
    # ~~TODO: Create evaluator_embeddings with model test-embedding-3-small~~
    llm, embeddings = _get_evaluators()

    # ~~TODO: Define an instance for each metric to evaluate~~
    evaluations = [
        (Faithfulness(llm=llm), 
            {
                _KEY_USER_INPUT: question, 
                _KEY_RESPONSE: answer, 
                _KEY_RETRIEVED_CONTEXTS: contexts
            }
        ),
        (AnswerRelevancy(llm=llm, embeddings=embeddings), 
            {
                _KEY_USER_INPUT: question, 
                _KEY_RESPONSE: answer, 
            }
        ),
        (ContextRelevance(llm=llm), 
            {
                _KEY_USER_INPUT: question, 
                _KEY_RETRIEVED_CONTEXTS: contexts
            }
        ),
    ]
    results: Dict[str, float] = {}

    # ~~TODO: Evaluate the response using the metrics~~
    for metric, kwargs in evaluations:
        try:
            results[metric.name] = metric.score(**kwargs).value
        except Exception as e:
            print(f"⚠️{metric.name} failed: {e}")
            results[metric.name] = float("nan")

    # ~~TODO: Return the evaluation results~~
    return results