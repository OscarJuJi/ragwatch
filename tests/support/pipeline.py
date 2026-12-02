"""Pipeline wiring with fakes: sample index, scripted providers, in-memory request log."""

from ragwatch.generation.limits import CircuitBreaker
from ragwatch.generation.pricing import Price
from ragwatch.generation.prompts import PromptTemplate
from ragwatch.generation.router import ProviderRouter, ProviderSlot
from ragwatch.pipeline import RagPipeline
from ragwatch.retrieval.config import RetrievalConfig
from tests.support.retrieval import make_retriever

TEST_PROMPT = PromptTemplate(
    "answer",
    "answer/test@00000000",
    "Answer only from the numbered blocks and cite them as [n].",
    "{context}\n\nQuestion: {question}",
)


class InMemoryRequestLog:
    def __init__(self):
        self.results = []
        self.feedback = []

    def submit(self, result):
        self.results.append(result)

    def add_feedback(self, request_id, rating, reason):
        """The rated request's variant, or None for an unknown request (as RequestLog does)."""
        rated = next((r for r in self.results if r.request_id == request_id), None)
        if rated is None:
            return None
        self.feedback.append((request_id, rating, reason))
        return rated.variant


def make_router(*providers, failover=True, tracer=None, capture_content=False):
    slots = {p.name: ProviderSlot(p, CircuitBreaker(), Price()) for p in providers}
    return ProviderRouter(
        slots,
        primary=providers[0].name,
        failover=failover,
        sleep=lambda seconds: None,
        tracer=tracer,
        capture_content=capture_content,
    )


def make_pipeline(
    *providers,
    request_log=None,
    config=None,
    embedder=None,
    router=None,
    reranker=None,
    tracer=None,
    capture_content=False,
    faults=None,
):
    config = config or RetrievalConfig(reranker="none")
    retriever = make_retriever(
        embedder=embedder,
        reranker=reranker,
        config=config,
        tracer=tracer,
        capture_content=capture_content,
        faults=faults,
    )
    return RagPipeline(
        retriever,
        router or make_router(*providers, tracer=tracer, capture_content=capture_content),
        TEST_PROMPT,
        config,
        request_log,
        release="test",
        variant="stable",
        tracer=tracer,
        capture_content=capture_content,
        faults=faults,
    )
