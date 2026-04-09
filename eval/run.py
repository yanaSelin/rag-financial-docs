"""Evaluation pipeline for the financial RAG system.

Measures four metrics against the PatronusAI/financebench golden dataset:

- Recall@5            — was the evidence page in the top-5 retrieved chunks? (rule-based)
- Faithfulness        — are answer claims grounded in context? (deepeval LLM-judge)
- Answer Relevancy    — is the answer relevant to the question? (deepeval LLM-judge)
- Contextual Precision— are relevant chunks ranked first? (deepeval LLM-judge)

Usage:
    python -m eval.run
    python -m eval.run --sample 5
    python -m eval.run --out results/eval.json
"""

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

load_dotenv()
logger = logging.getLogger(__name__)

# Disable deepeval telemetry / cloud logging.
import os
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from domain import INDEXED_DOC_NAMES  # noqa: E402 — after sys.path setup

EVAL_ROLE = "admin"


# ------------------------------------------------------------------
# Data classes
# ------------------------------------------------------------------

@dataclass
class ExampleResult:
    """Per-example evaluation result."""
    question: str
    doc_name: str
    evidence_page: int
    ground_truth: str
    system_answer: str
    retrieved_pages: list[int]
    retrieval_hit: bool           # Recall@5 — evidence page in top-5
    faithfulness: float           # deepeval FaithfulnessMetric
    answer_relevancy: float       # deepeval AnswerRelevancyMetric
    contextual_precision: float   # deepeval ContextualPrecisionMetric
    # Reasoning from deepeval judge
    faithfulness_reason: str | None = None
    answer_relevancy_reason: str | None = None
    contextual_precision_reason: str | None = None
    # Per-chunk verdicts (list of dicts)
    contextual_precision_verdicts: list | None = None


@dataclass
class EvalReport:
    """Aggregated evaluation report."""
    n_examples: int
    recall_at_5: float            # primary metric (exact page match)
    mean_faithfulness: float
    mean_answer_relevancy: float
    mean_contextual_precision: float
    examples: list[ExampleResult]


# ------------------------------------------------------------------
# Dataset loading
# ------------------------------------------------------------------

def load_golden_dataset(doc_names: list[str]) -> list[dict]:
    """Load FinanceBench Q&A pairs filtered to available indexed documents."""
    logger.info("Loading PatronusAI/financebench from HuggingFace...")
    dataset = load_dataset("PatronusAI/financebench", split="train")
    filtered = [
        {
            "question": row["question"],
            "answer": row["answer"],
            "doc_name": row["doc_name"],
            # FinanceBench evidence_page_num is 0-indexed; our chunks use 1-indexed pages.
            "evidence_page_num": row["evidence"][0]["evidence_page_num"] + 1 if row["evidence"] else -1,
        }
        for row in dataset
        if row["doc_name"] in doc_names
    ]
    logger.info("Loaded %d eval examples for docs: %s", len(filtered), doc_names)
    return filtered


# ------------------------------------------------------------------
# DeepEval metrics setup
# ------------------------------------------------------------------

def _make_deepeval_metrics(judge):
    """Instantiate the three deepeval metrics backed by our Azure judge."""
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        FaithfulnessMetric,
    )

    # threshold=0 means we always get a score (no pass/fail short-circuit).
    return {
        "faithfulness":          FaithfulnessMetric(model=judge, threshold=0, verbose_mode=False),
        "answer_relevancy":      AnswerRelevancyMetric(model=judge, threshold=0, verbose_mode=False),
        "contextual_precision":  ContextualPrecisionMetric(model=judge, threshold=0, verbose_mode=False),
    }


def _run_deepeval(metrics: dict, question: str, answer: str, ground_truth: str, context_chunks: list[str]) -> dict:
    """Run all four deepeval metrics on one example. Returns dict with scores, reasons, verdicts."""
    from deepeval.test_case import LLMTestCase

    test_case = LLMTestCase(
        input=question,
        actual_output=answer,
        expected_output=ground_truth,
        retrieval_context=context_chunks,
    )

    result: dict = {"scores": {}, "reasons": {}, "verdicts": {}}
    for name, metric in metrics.items():
        try:
            metric.measure(test_case)
            result["scores"][name] = metric.score if metric.score is not None else 0.0
            result["reasons"][name] = getattr(metric, "reason", None)
            raw_verdicts = getattr(metric, "verdicts", None)
            if raw_verdicts is not None:
                result["verdicts"][name] = [
                    v.__dict__ if hasattr(v, "__dict__") else str(v)
                    for v in raw_verdicts
                ]
        except Exception as exc:
            logger.warning("DeepEval metric '%s' failed: %s", name, exc)
            result["scores"][name] = 0.0
            result["reasons"][name] = f"ERROR: {exc}"
    return result


# ------------------------------------------------------------------
# Eval loop
# ------------------------------------------------------------------

def run_eval(sample: int | None = None, out_path: str | None = None) -> EvalReport:
    """Run the full evaluation pipeline and return a report."""
    from chain import RAGChain
    from eval.azure_judge import AzureJudge
    from llm import LLMClient
    from retriever import Retriever
    from vector_store import VectorStore

    llm = LLMClient()
    store = VectorStore(llm=llm)
    retriever = Retriever(store=store, llm=llm, top_k=5)
    chain = RAGChain(llm=llm, retriever=retriever)

    judge = AzureJudge(llm)
    deepeval_metrics = _make_deepeval_metrics(judge)

    indexed = store.indexed_docs()
    if not indexed:
        raise RuntimeError("No documents indexed. Run: python scripts/ingest.py")

    eval_docs = [d for d in INDEXED_DOC_NAMES if d in indexed]
    examples = load_golden_dataset(eval_docs)

    if sample:
        examples = examples[:sample]
        logger.info("Sampling first %d examples", sample)

    results: list[ExampleResult] = []

    for i, ex in enumerate(examples):
        logger.info("[%d/%d] %s — %s", i + 1, len(examples), ex["doc_name"], ex["question"][:60])

        try:
            result = chain.run(question=ex["question"], role=EVAL_ROLE)
            system_answer = result.response.answer
            docs = result.docs
        except PermissionError as exc:
            logger.error("Chain failed (access denied): %s", exc)
            continue
        except Exception as exc:
            logger.warning("Chain failed for example %d: %s", i, exc)
            system_answer = ""
            docs = []

        retrieved_pages = [d.metadata.get("page", -1) for d in docs]
        retrieval_hit = ex["evidence_page_num"] in retrieved_pages
        context_chunks = [d.metadata.get("raw_table") or d.page_content for d in docs]

        de = _run_deepeval(
            deepeval_metrics,
            question=ex["question"],
            answer=system_answer if system_answer else "No answer generated.",
            ground_truth=ex["answer"],
            context_chunks=context_chunks,
        )
        scores = de["scores"]

        results.append(ExampleResult(
            question=ex["question"],
            doc_name=ex["doc_name"],
            evidence_page=ex["evidence_page_num"],
            ground_truth=ex["answer"],
            system_answer=system_answer,
            retrieved_pages=retrieved_pages,
            retrieval_hit=retrieval_hit,
            faithfulness=scores["faithfulness"],
            answer_relevancy=scores["answer_relevancy"],
            contextual_precision=scores["contextual_precision"],
            faithfulness_reason=de["reasons"].get("faithfulness"),
            answer_relevancy_reason=de["reasons"].get("answer_relevancy"),
            contextual_precision_reason=de["reasons"].get("contextual_precision"),
            contextual_precision_verdicts=de["verdicts"].get("contextual_precision"),
        ))

    n = len(results)
    report = EvalReport(
        n_examples=n,
        recall_at_5=sum(r.retrieval_hit for r in results) / n if n else 0.0,
        mean_faithfulness=sum(r.faithfulness for r in results) / n if n else 0.0,
        mean_answer_relevancy=sum(r.answer_relevancy for r in results) / n if n else 0.0,
        mean_contextual_precision=sum(r.contextual_precision for r in results) / n if n else 0.0,
        examples=results,
    )

    _print_report(report)

    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(asdict(report), f, indent=2)
        logger.info("Report saved: %s", out_path)

    return report


def _print_report(report: EvalReport) -> None:
    print("\n" + "=" * 56)
    print(f"Evaluation Results  (n={report.n_examples})")
    print("=" * 56)
    print(f"Recall@5              : {report.recall_at_5:.3f}  (target ≥ 0.65)")
    print(f"Faithfulness          : {report.mean_faithfulness:.3f}  (deepeval LLM-judge)")
    print(f"Answer Relevancy      : {report.mean_answer_relevancy:.3f}  (deepeval LLM-judge)")
    print(f"Contextual Precision  : {report.mean_contextual_precision:.3f}  (deepeval LLM-judge)")
    print("=" * 56)

    failures = [r for r in report.examples if not r.retrieval_hit]
    if failures:
        print(f"\nRecall@5 misses ({len(failures)}):")
        for r in failures[:8]:
            print(f"  [{r.doc_name} p{r.evidence_page}] {r.question[:70]}")
            print(f"    retrieved: {r.retrieved_pages}")

    # DeepEval reasoning — sorted by contextual_precision ascending to show worst cases first
    print("\n" + "=" * 56)
    print("DeepEval Reasoning (sorted by Contextual Precision ↑)")
    print("=" * 56)
    sorted_examples = sorted(report.examples, key=lambda r: r.contextual_precision)
    for r in sorted_examples:
        print(f"\n[{r.doc_name} p{r.evidence_page}] cPrec={r.contextual_precision:.2f} faith={r.faithfulness:.2f}")
        print(f"  Q: {r.question[:80]}")
        if r.contextual_precision_reason:
            print(f"  Precision reason : {r.contextual_precision_reason}")
        if r.faithfulness_reason:
            print(f"  Faithfulness     : {r.faithfulness_reason}")
        if r.contextual_precision_verdicts:
            print("  Precision verdicts (per chunk):")
            for i, v in enumerate(r.contextual_precision_verdicts[:5]):
                verdict = v.get("verdict", "?") if isinstance(v, dict) else v
                reason = v.get("reason", "") if isinstance(v, dict) else ""
                print(f"    chunk[{i}] → {verdict}  {reason[:100]}")


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Evaluate the financial RAG system")
    parser.add_argument("--sample", type=int, default=None, metavar="N",
                        help="Evaluate only the first N examples")
    parser.add_argument("--out", default="results/eval_deepeval.json", metavar="PATH",
                        help="Output path for JSON report")
    args = parser.parse_args()

    run_eval(sample=args.sample, out_path=args.out)


if __name__ == "__main__":
    main()
