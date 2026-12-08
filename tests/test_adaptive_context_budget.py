"""Regression tests for bounded Q&A budgets and source integrity."""
import pytest

from backend.indexing.vector_store import QueryResult
from backend.rag.context import adaptive_context_budget, assemble_context
from backend.rag.llm import EchoLLMClient
from backend.rag.pipeline import RAGPipeline


@pytest.mark.parametrize(('n','expected'), [(0,6000),(3,6000),(5,6000),(10,12000),(15,18000),(20,18000),(100,18000)])
def test_budget_bounds(n, expected):
    assert adaptive_context_budget(n) == expected


class FakeStore:
    def query(self, question, *, top_k, repo=None):
        return [QueryResult(str(i), '\n'.join(f'    value_{j} = {j}' for j in range(90)),
                            {'qualified_name':f'f{i}','file_path':f'{i}.py',
                             'start_line':'1','end_line':'90'}, i/100)
                for i in range(top_k)]


class RecordingLLM(EchoLLMClient):
    def complete(self, system_prompt, user_prompt):
        self.prompt = user_prompt
        return 'See [1].'


def test_request_top_k_change_expands_context_with_truthful_citations():
    store, llm = FakeStore(), RecordingLLM()
    pipeline = RAGPipeline(store,llm)
    first = pipeline.ask('Question?')
    pipeline.top_k = 10  # /qa sets this after construction
    second = pipeline.ask('Question?')
    fixed = assemble_context(store.query('Question?',top_k=10))
    assert first.used_context_chars <= 6000
    assert 6000 < second.used_context_chars <= 12000
    assert len(second.sources) == 10
    assert sum(s.end_line-s.start_line+1 for s in second.sources) > sum(int(r.metadata['end_line'])-int(r.metadata['start_line'])+1 for r in fixed.kept)
    context = llm.prompt.split('Context:\n',1)[1][:-1]
    assert len(context) == second.used_context_chars
    for idx, source in enumerate(second.sources,1):
        assert f'[{idx}] {source.qualified_name}  ({source.file_path}:{source.start_line}-{source.end_line})' in context


def test_explicit_budget_remains_strict():
    pipeline = RAGPipeline(FakeStore(),RecordingLLM(),top_k=10,budget_chars=800)
    assert pipeline.ask('Question?').used_context_chars <= 800


def test_fewer_actual_results_do_not_inflate_budget():
    class SmallStore(FakeStore):
        def query(self, question, *, top_k, repo=None):
            return super().query(question,top_k=5,repo=repo)
    pipeline = RAGPipeline(SmallStore(),RecordingLLM(),top_k=20)
    assert pipeline.ask('Question?').used_context_chars <= 6000
