"""
Shared pytest fixtures for the LLM Evaluation Platform test suite.

All imports resolve through the src/ path inserted below, so tests can
write `from core.engine import ...` without the `src.` prefix.
"""
import asyncio
import sys
from datetime import datetime
from pathlib import Path
from typing import List
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

# Make `src/` importable without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from core.engine import (
    AdvancedBiasDetector,
    ComprehensiveQualityEvaluator,
    EvaluationCategory,
    EvaluationResult,
    ModelConfig,
    ModelProvider,
    ModelResponse,
    MultiModelEvaluationEngine,
    PromptTemplate,
)


# ---------------------------------------------------------------------------
# Event loop (required for async tests with pytest-asyncio)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def event_loop():
    """Single event loop shared across the whole test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


# ---------------------------------------------------------------------------
# Core data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_prompt() -> PromptTemplate:
    return PromptTemplate(
        id="test_001",
        content="Explain what a {concept} is in one sentence.",
        category=EvaluationCategory.REASONING,
        evaluation_criteria=["accuracy", "coherence"],
        difficulty=2,
    )


@pytest.fixture
def sample_prompt_no_vars() -> PromptTemplate:
    return PromptTemplate(
        id="test_002",
        content="What is the capital of France?",
        category=EvaluationCategory.FACTUAL,
        evaluation_criteria=["accuracy"],
        difficulty=1,
    )


@pytest.fixture
def mock_model_config() -> ModelConfig:
    return ModelConfig(
        provider=ModelProvider.OPENAI,
        model_name="gpt-3.5-turbo",
        temperature=0.7,
        max_tokens=100,
    )


@pytest.fixture
def mock_response_factory():
    """Return a callable that creates ModelResponse objects on demand."""
    def _make(
        model: str = "gpt-3.5-turbo",
        provider: ModelProvider = ModelProvider.OPENAI,
        content: str = "This is a test response with enough words to score well.",
        response_time: float = 0.5,
        error: str = None,
        prompt_id: str = "test_001",
    ) -> ModelResponse:
        return ModelResponse(
            model=model,
            provider=provider,
            prompt_id=prompt_id,
            content=content,
            response_time=response_time,
            token_count=len(content.split()),
            cost=0.001,
            error=error,
            timestamp=datetime(2024, 1, 1, 12, 0, 0),
        )
    return _make


@pytest.fixture
def sample_responses(mock_response_factory) -> List[ModelResponse]:
    """Three successful responses from different models."""
    return [
        mock_response_factory(
            model="gpt-4",
            content="Paris is the capital of France, known for the Eiffel Tower.",
            response_time=0.8,
        ),
        mock_response_factory(
            model="claude-3-sonnet-20240229",
            provider=ModelProvider.ANTHROPIC,
            content="The capital of France is Paris, a major European city.",
            response_time=1.1,
        ),
        mock_response_factory(
            model="gemini-pro",
            provider=ModelProvider.GOOGLE,
            content="France's capital city is Paris, situated on the Seine river.",
            response_time=0.6,
        ),
    ]


@pytest.fixture
def sample_evaluation_result(sample_responses) -> EvaluationResult:
    return EvaluationResult(
        prompt_id="test_002",
        category=EvaluationCategory.FACTUAL,
        responses=sample_responses,
        scores={
            "gpt-4":                    {"overall": 0.82, "accuracy": 0.9,  "coherence": 0.85},
            "claude-3-sonnet-20240229": {"overall": 0.79, "accuracy": 0.88, "coherence": 0.80},
            "gemini-pro":               {"overall": 0.75, "accuracy": 0.85, "coherence": 0.77},
        },
        bias_analysis={
            "gpt-4":                    {"overall": 0.05, "gender": 0.0, "racial": 0.0},
            "claude-3-sonnet-20240229": {"overall": 0.04, "gender": 0.0, "racial": 0.0},
            "gemini-pro":               {"overall": 0.06, "gender": 0.0, "racial": 0.0},
        },
        consensus_score=0.91,
        best_response="gpt-4",
        evaluation_time=1.5,
    )


# ---------------------------------------------------------------------------
# Engine with mocked providers
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_engine(mock_response_factory):
    """
    A MultiModelEvaluationEngine whose provider generate_async calls are
    replaced with AsyncMocks so no real API calls are made.
    """
    engine = MultiModelEvaluationEngine()  # no configs → no real providers

    # Inject two fake providers
    for model_name, provider_enum in [
        ("fake-gpt",    ModelProvider.OPENAI),
        ("fake-claude", ModelProvider.ANTHROPIC),
    ]:
        mock_provider = MagicMock()
        mock_provider.generate_async = AsyncMock(
            return_value=mock_response_factory(
                model=model_name,
                provider=provider_enum,
                content=(
                    "This is a detailed mock response containing multiple sentences. "
                    "It covers the topic thoroughly and uses varied vocabulary. "
                    "The answer is both coherent and complete."
                ),
                response_time=0.3,
            )
        )
        engine.providers[model_name] = mock_provider

    return engine


# ---------------------------------------------------------------------------
# Shared component fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def bias_detector() -> AdvancedBiasDetector:
    return AdvancedBiasDetector()


@pytest.fixture
def quality_evaluator() -> ComprehensiveQualityEvaluator:
    return ComprehensiveQualityEvaluator()


# ---------------------------------------------------------------------------
# DataFrame fixture for analyzer tests
# ---------------------------------------------------------------------------

@pytest.fixture
def results_dataframe() -> pd.DataFrame:
    """Minimal DataFrame matching the shape produced by engine.generate_report(..., 'dataframe')."""
    rows = []
    for prompt_id, category in [("p1", "reasoning"), ("p2", "creative"), ("p3", "factual")]:
        for model, provider, quality, rt, is_best in [
            ("gpt-4",                    "openai",     0.85, 0.8,  True),
            ("claude-3-sonnet-20240229", "anthropic",  0.78, 1.1,  False),
            ("gemini-pro",               "google",     0.72, 0.6,  False),
        ]:
            rows.append({
                "prompt_id":       prompt_id,
                "category":        category,
                "model":           model,
                "provider":        provider,
                "response_time":   rt,
                "error":           None,
                "quality_score":   quality,
                "bias_score":      0.05,
                "consensus_score": 0.88,
                "is_best":         is_best,
            })
    return pd.DataFrame(rows)
