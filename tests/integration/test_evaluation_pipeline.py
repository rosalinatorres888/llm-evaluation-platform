"""
Integration tests for the end-to-end evaluation pipeline.

These tests exercise multiple components together (engine + bias detector +
quality evaluator + analyzer) using fully mocked LLM providers, so no real
API keys are needed.
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from core.engine import (
    EvaluationCategory,
    EvaluationResult,
    ModelConfig,
    ModelProvider,
    ModelResponse,
    MultiModelEvaluationEngine,
    PromptTemplate,
)


# ============================================================================
# Helpers
# ============================================================================

def _make_engine_with_mocks(*model_specs: tuple[str, ModelProvider, str]) -> MultiModelEvaluationEngine:
    """
    Build an engine whose providers are replaced by AsyncMocks.

    model_specs: (model_name, provider_enum, response_content)
    """
    engine = MultiModelEvaluationEngine()
    for model_name, provider_enum, content in model_specs:
        mock = MagicMock()
        mock.generate_async = AsyncMock(
            return_value=ModelResponse(
                model=model_name,
                provider=provider_enum,
                prompt_id="",
                content=content,
                response_time=0.25,
                token_count=len(content.split()),
                cost=0.0005,
            )
        )
        engine.providers[model_name] = mock
    return engine


RESPONSE_A = (
    "Recursion is a technique where a function calls itself to solve smaller "
    "instances of the same problem. It requires a base case to terminate. "
    "Classic examples include factorial and Fibonacci calculations."
)
RESPONSE_B = (
    "A recursive function solves problems by breaking them into smaller "
    "sub-problems of the same type. A base case prevents infinite loops. "
    "Merge sort and tree traversal are common recursive algorithms."
)
RESPONSE_C = (
    "Recursion means a function refers to itself during execution. Each call "
    "reduces the problem size until a base case is reached. Binary search "
    "can be implemented recursively."
)


# ============================================================================
# Single-prompt evaluation
# ============================================================================

class TestEvaluatePromptAsync:

    @pytest.mark.asyncio
    async def test_result_has_correct_prompt_id(self, sample_prompt_no_vars):
        engine = _make_engine_with_mocks(
            ("fake-gpt", ModelProvider.OPENAI, RESPONSE_A),
        )
        result = await engine.evaluate_prompt_async(sample_prompt_no_vars)
        assert result.prompt_id == sample_prompt_no_vars.id

    @pytest.mark.asyncio
    async def test_result_category_matches_prompt(self, sample_prompt_no_vars):
        engine = _make_engine_with_mocks(
            ("fake-gpt", ModelProvider.OPENAI, RESPONSE_A),
        )
        result = await engine.evaluate_prompt_async(sample_prompt_no_vars)
        assert result.category == sample_prompt_no_vars.category

    @pytest.mark.asyncio
    async def test_responses_collected_for_all_models(self, sample_prompt_no_vars):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI,    RESPONSE_A),
            ("model-b", ModelProvider.ANTHROPIC, RESPONSE_B),
        )
        result = await engine.evaluate_prompt_async(sample_prompt_no_vars)
        model_names = {r.model for r in result.responses}
        assert model_names == {"model-a", "model-b"}

    @pytest.mark.asyncio
    async def test_scores_computed_for_valid_responses(self, sample_prompt_no_vars):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI,    RESPONSE_A),
            ("model-b", ModelProvider.ANTHROPIC, RESPONSE_B),
        )
        result = await engine.evaluate_prompt_async(sample_prompt_no_vars)
        assert "model-a" in result.scores
        assert "overall" in result.scores["model-a"]

    @pytest.mark.asyncio
    async def test_bias_analysis_computed_for_valid_responses(self, sample_prompt_no_vars):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI, RESPONSE_A),
        )
        result = await engine.evaluate_prompt_async(sample_prompt_no_vars)
        assert "model-a" in result.bias_analysis
        assert "overall" in result.bias_analysis["model-a"]

    @pytest.mark.asyncio
    async def test_best_response_is_one_of_the_model_names(self, sample_prompt_no_vars):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI,    RESPONSE_A),
            ("model-b", ModelProvider.ANTHROPIC, RESPONSE_B),
        )
        result = await engine.evaluate_prompt_async(sample_prompt_no_vars)
        assert result.best_response in {"model-a", "model-b"}

    @pytest.mark.asyncio
    async def test_consensus_score_in_unit_interval(self, sample_prompt_no_vars):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI,    RESPONSE_A),
            ("model-b", ModelProvider.ANTHROPIC, RESPONSE_B),
        )
        result = await engine.evaluate_prompt_async(sample_prompt_no_vars)
        assert 0.0 <= result.consensus_score <= 1.0

    @pytest.mark.asyncio
    async def test_error_response_excluded_from_scores(self, sample_prompt_no_vars):
        engine = _make_engine_with_mocks(
            ("good-model", ModelProvider.OPENAI, RESPONSE_A),
        )
        # Add a provider that returns an error response
        bad_mock = MagicMock()
        bad_mock.generate_async = AsyncMock(
            return_value=ModelResponse(
                model="bad-model",
                provider=ModelProvider.ANTHROPIC,
                prompt_id="",
                content="",
                response_time=0.1,
                error="API timeout",
            )
        )
        engine.providers["bad-model"] = bad_mock

        result = await engine.evaluate_prompt_async(sample_prompt_no_vars)

        assert "good-model" in result.scores
        assert "bad-model" not in result.scores


# ============================================================================
# Caching
# ============================================================================

class TestCaching:

    @pytest.mark.asyncio
    async def test_same_prompt_returns_cached_result(self, sample_prompt_no_vars):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI, RESPONSE_A),
        )
        result1 = await engine.evaluate_prompt_async(sample_prompt_no_vars)
        result2 = await engine.evaluate_prompt_async(sample_prompt_no_vars)

        # The provider should have been called exactly once
        engine.providers["model-a"].generate_async.assert_called_once()
        assert result1 is result2

    @pytest.mark.asyncio
    async def test_different_prompts_are_evaluated_independently(self):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI, RESPONSE_A),
        )
        p1 = PromptTemplate("id_1", "First question?",  EvaluationCategory.FACTUAL)
        p2 = PromptTemplate("id_2", "Second question?", EvaluationCategory.FACTUAL)

        r1 = await engine.evaluate_prompt_async(p1)
        r2 = await engine.evaluate_prompt_async(p2)

        assert engine.providers["model-a"].generate_async.call_count == 2
        assert r1.prompt_id != r2.prompt_id


# ============================================================================
# Batch evaluation
# ============================================================================

class TestBatchEvaluate:

    def test_batch_evaluate_returns_all_results(self):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI,    RESPONSE_A),
            ("model-b", ModelProvider.ANTHROPIC, RESPONSE_B),
        )
        prompts = [
            PromptTemplate(f"p{i}", f"Question {i}?", EvaluationCategory.REASONING)
            for i in range(4)
        ]
        results = engine.batch_evaluate(prompts, parallel=True, max_workers=2)
        assert len(results) == 4

    def test_batch_evaluate_sequential_returns_all_results(self):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI, RESPONSE_A),
        )
        prompts = [
            PromptTemplate(f"p{i}", f"Q {i}?", EvaluationCategory.FACTUAL)
            for i in range(3)
        ]
        results = engine.batch_evaluate(prompts, parallel=False)
        assert len(results) == 3

    def test_batch_evaluate_handles_provider_error_gracefully(self):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI, RESPONSE_A),
        )
        # Add a provider that raises an exception
        failing_mock = MagicMock()
        failing_mock.generate_async = AsyncMock(side_effect=RuntimeError("Network error"))
        engine.providers["failing-model"] = failing_mock

        prompts = [PromptTemplate("p1", "Test?", EvaluationCategory.FACTUAL)]
        # Should not raise; the failing provider produces an error response
        results = engine.batch_evaluate(prompts, parallel=True)
        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_batch_evaluate_async_respects_concurrency(self):
        """All prompts are awaited; the semaphore must not deadlock."""
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI, RESPONSE_A),
        )
        prompts = [
            PromptTemplate(f"p{i}", f"Q {i}?", EvaluationCategory.REASONING)
            for i in range(6)
        ]
        results = await engine.batch_evaluate_async(prompts, max_concurrency=2)
        assert len(results) == 6


# ============================================================================
# Variable substitution in prompts
# ============================================================================

class TestVariableSubstitution:

    @pytest.mark.asyncio
    async def test_variables_are_expanded_before_sending_to_provider(self):
        engine = _make_engine_with_mocks(
            ("model-a", ModelProvider.OPENAI, RESPONSE_A),
        )
        tpl = PromptTemplate(
            id="var_001",
            content="Explain {topic} to a {audience}.",
            category=EvaluationCategory.TECHNICAL,
        )
        result = await engine.evaluate_prompt_async(
            tpl, variables={"topic": "recursion", "audience": "student"}
        )
        # Verify the provider received the expanded prompt
        call_args = engine.providers["model-a"].generate_async.call_args
        assert "recursion" in call_args[0][0]
        assert "student"   in call_args[0][0]
        assert "{topic}"   not in call_args[0][0]


# ============================================================================
# generate_report – dataframe shape
# ============================================================================

class TestGenerateReportIntegration:

    def test_dataframe_rows_match_total_responses(self, sample_evaluation_result):
        engine = MultiModelEvaluationEngine()
        df = engine.generate_report([sample_evaluation_result], "dataframe")
        expected_rows = len(sample_evaluation_result.responses)
        assert len(df) == expected_rows

    def test_is_best_column_marks_correct_model(self, sample_evaluation_result):
        engine = MultiModelEvaluationEngine()
        df = engine.generate_report([sample_evaluation_result], "dataframe")
        best_rows = df[df["is_best"]]
        assert all(best_rows["model"] == sample_evaluation_result.best_response)

    def test_multiple_results_produce_correct_row_count(self, sample_evaluation_result):
        engine = MultiModelEvaluationEngine()
        results = [sample_evaluation_result, sample_evaluation_result]
        df = engine.generate_report(results, "dataframe")
        expected = len(sample_evaluation_result.responses) * 2
        assert len(df) == expected


# ============================================================================
# PerformanceAnalyzer integration
# ============================================================================

class TestPerformanceAnalyzerIntegration:

    def test_rankings_have_correct_columns(self, results_dataframe):
        from analytics.analyzer import PerformanceAnalyzer
        analyzer = PerformanceAnalyzer(results_dataframe)
        rankings = analyzer.get_model_rankings()
        for col in ["model", "quality_rank", "speed_rank", "reliability_rank", "overall_rank"]:
            assert col in rankings.columns

    def test_rankings_cover_all_models(self, results_dataframe):
        from analytics.analyzer import PerformanceAnalyzer
        analyzer = PerformanceAnalyzer(results_dataframe)
        rankings = analyzer.get_model_rankings()
        assert set(rankings["model"]) == set(results_dataframe["model"].unique())

    def test_quality_rank_1_has_highest_quality(self, results_dataframe):
        from analytics.analyzer import PerformanceAnalyzer
        analyzer = PerformanceAnalyzer(results_dataframe)
        rankings = analyzer.get_model_rankings()

        best_model = rankings.loc[rankings["quality_rank"] == 1, "model"].iloc[0]
        best_quality = results_dataframe.groupby("model")["quality_score"].mean()[best_model]
        all_qualities = results_dataframe.groupby("model")["quality_score"].mean()
        assert best_quality == all_qualities.max()

    def test_speed_rank_1_has_lowest_response_time(self, results_dataframe):
        from analytics.analyzer import PerformanceAnalyzer
        analyzer = PerformanceAnalyzer(results_dataframe)
        rankings = analyzer.get_model_rankings()

        fastest_model = rankings.loc[rankings["speed_rank"] == 1, "model"].iloc[0]
        fastest_time = results_dataframe.groupby("model")["response_time"].mean()[fastest_model]
        all_times = results_dataframe.groupby("model")["response_time"].mean()
        assert fastest_time == all_times.min()

    def test_statistical_comparison_returns_anova_result(self, results_dataframe):
        from analytics.analyzer import PerformanceAnalyzer
        analyzer = PerformanceAnalyzer(results_dataframe)
        result = analyzer.statistical_comparison("quality_score")
        assert "anova" in result
        assert "f_statistic" in result["anova"]
        assert "p_value" in result["anova"]


# ============================================================================
# CostAnalyzer integration
# ============================================================================

class TestCostAnalyzerIntegration:

    def test_cost_quality_analysis_has_model_column(self, results_dataframe):
        from analytics.analyzer import CostAnalyzer
        analyzer = CostAnalyzer()
        result = analyzer.cost_quality_analysis(results_dataframe)
        assert "model" in result.columns

    def test_calculate_costs_returns_one_row_per_model(self, results_dataframe):
        from analytics.analyzer import CostAnalyzer
        analyzer = CostAnalyzer()
        costs = analyzer.calculate_costs(results_dataframe)
        assert len(costs) == results_dataframe["model"].nunique()
