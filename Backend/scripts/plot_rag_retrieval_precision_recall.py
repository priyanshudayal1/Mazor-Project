from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import settings
from app.retriever import retrieve

K_VALUES = [1, 3, 5, 10]
LEGAL_TEMPLATES = [
    'What is the definition and scope under the {act_name}?',
    'Summarize the key compliance requirements in the {act_name}.',
    'Which provisions of the {act_name} are relevant to licensing and penalties?',
    'Explain the legal framework established by the {act_name}.',
]
PETITION_TEMPLATES = [
    (
        'Draft a petition strategy under the {act_name} where authorities failed to follow '
        'mandatory statutory procedure and the petitioner seeks appropriate relief.'
    ),
    (
        'Prepare petition drafting guidance relying on the {act_name} for challenge to an '
        'adverse administrative action.'
    ),
    (
        'For a writ-style petition, identify legal grounds and relief framework using the {act_name}.'
    ),
    (
        'Generate petition-focused legal points from the {act_name} for interim and final relief prayers.'
    ),
]


@dataclass
class EvalCase:
    prompt: str
    relevant_files: list[str]


def _clean_act_name(file_name: str) -> str:
    value = Path(file_name).stem
    value = value.replace("_", " ")
    value = value.replace("-", " ")
    value = re.sub(r"\s+", " ", value)
    value = value.replace("..", ".")
    return value.strip()


def _list_candidate_act_files() -> list[str]:
    files = [p.name for p in settings.laws_dir.rglob("*.pdf")]

    def score(file_name: str) -> tuple[int, int, str]:
        lower = file_name.lower()
        has_act = 1 if "act" in lower else 0
        has_year = 1 if re.search(r"\b(18|19|20)\d{2}\b", lower) else 0
        return (has_act, has_year, lower)

    ranked = sorted(files, key=score, reverse=True)
    return ranked


def _build_cases(file_names: list[str], templates: list[str], target_count: int) -> list[EvalCase]:
    if not file_names:
        return []

    cases: list[EvalCase] = []
    idx = 0

    while len(cases) < target_count:
        file_name = file_names[idx % len(file_names)]
        template = templates[idx % len(templates)]
        act_name = _clean_act_name(file_name)
        prompt = template.format(act_name=act_name)
        cases.append(EvalCase(prompt=prompt, relevant_files=[file_name]))
        idx += 1

    return cases


def _evaluate_cases(cases: list[EvalCase], k_values: list[int]) -> dict[str, list[float]]:
    max_k = max(k_values)
    precision_sums = {k: 0.0 for k in k_values}
    recall_sums = {k: 0.0 for k in k_values}

    for case in cases:
        docs = retrieve(case.prompt, doc_type_filter="bare_act", k=max_k)
        retrieved_files = [str((doc.metadata or {}).get("source_file") or "") for doc in docs]

        for k in k_values:
            top_k = retrieved_files[:k]
            relevant_count = sum(1 for source_file in top_k if source_file in case.relevant_files)
            precision = relevant_count / float(k)
            recall = 1.0 if relevant_count > 0 else 0.0
            precision_sums[k] += precision
            recall_sums[k] += recall

    total = float(len(cases)) if cases else 1.0
    return {
        "precision": [precision_sums[k] / total for k in k_values],
        "recall": [recall_sums[k] / total for k in k_values],
    }


def _plot_precision_recall(
    title: str,
    metrics: dict[str, list[float]],
    k_values: list[int],
    save_path: Path,
) -> None:
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, metrics["precision"], marker="o", linewidth=2.2, label="Precision@K")
    plt.plot(k_values, metrics["recall"], marker="s", linewidth=2.2, label="Recall@K")
    plt.title(title)
    plt.xlabel("K (Top-K Retrieved Documents)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3, linestyle="--")
    plt.xticks(k_values)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def _plot_comparison(
    legal_metrics: dict[str, list[float]],
    petition_metrics: dict[str, list[float]],
    k_values: list[int],
    save_path: Path,
) -> None:
    plt.figure(figsize=(11, 6.5))
    plt.plot(k_values, legal_metrics["precision"], marker="o", linewidth=2.2, label="Legal Precision@K")
    plt.plot(k_values, legal_metrics["recall"], marker="s", linewidth=2.2, label="Legal Recall@K")
    plt.plot(
        k_values,
        petition_metrics["precision"],
        marker="^",
        linewidth=2.2,
        linestyle="--",
        label="Petition Precision@K",
    )
    plt.plot(
        k_values,
        petition_metrics["recall"],
        marker="d",
        linewidth=2.2,
        linestyle="--",
        label="Petition Recall@K",
    )
    plt.title("RAG Retrieval Comparison: Legal Query vs Petition Drafting")
    plt.xlabel("K (Top-K Retrieved Documents)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3, linestyle="--")
    plt.xticks(k_values)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def _write_summary_json(
    save_path: Path,
    k_values: list[int],
    legal_metrics: dict[str, list[float]],
    petition_metrics: dict[str, list[float]],
    legal_count: int,
    petition_count: int,
) -> None:
    payload = {
        "k_values": k_values,
        "legal_query_count": legal_count,
        "petition_prompt_count": petition_count,
        "legal_query_metrics": legal_metrics,
        "petition_metrics": petition_metrics,
        "recall_definition": "File-hit Recall@K (1.0 if expected Act file appears in top-K; else 0.0)",
    }
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Precision@K and Recall@K for legal and petition RAG retrieval.")
    parser.add_argument(
        "--num-cases",
        type=int,
        default=20,
        help="Number of legal queries and petition prompts to evaluate each (default: 20).",
    )
    args = parser.parse_args()

    num_cases = max(12, int(args.num_cases))
    candidate_files = _list_candidate_act_files()
    if not candidate_files:
        raise RuntimeError(f"No PDF files found in laws directory: {settings.laws_dir}")

    legal_cases = _build_cases(candidate_files, LEGAL_TEMPLATES, num_cases)
    petition_cases = _build_cases(candidate_files, PETITION_TEMPLATES, num_cases)

    legal_metrics = _evaluate_cases(legal_cases, K_VALUES)
    petition_metrics = _evaluate_cases(petition_cases, K_VALUES)

    project_root = Path(__file__).resolve().parents[2]
    output_dirs = [
        project_root / "Backend" / "storage" / "reports" / "graphs",
        project_root / "Frontend" / "public" / "reports" / "graphs",
    ]
    for out_dir in output_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)

    legal_graph_name = "legal_query_retrieval_precision_recall_at_k.png"
    petition_graph_name = "petition_drafting_retrieval_precision_recall_at_k.png"
    comparison_graph_name = "rag_retrieval_precision_recall_comparison_at_k.png"
    summary_name = "rag_retrieval_precision_recall_summary.json"

    for out_dir in output_dirs:
        _plot_precision_recall(
            "Legal Query Retrieval Performance (Precision@K vs Recall@K)",
            legal_metrics,
            K_VALUES,
            out_dir / legal_graph_name,
        )
        _plot_precision_recall(
            "Petition Drafting Retrieval Performance (Precision@K vs Recall@K)",
            petition_metrics,
            K_VALUES,
            out_dir / petition_graph_name,
        )
        _plot_comparison(
            legal_metrics,
            petition_metrics,
            K_VALUES,
            out_dir / comparison_graph_name,
        )
        _write_summary_json(
            out_dir / summary_name,
            K_VALUES,
            legal_metrics,
            petition_metrics,
            len(legal_cases),
            len(petition_cases),
        )

    print("RAG retrieval evaluation complete.")
    print(f"Legal queries evaluated: {len(legal_cases)}")
    print(f"Petition prompts evaluated: {len(petition_cases)}")
    print("Generated files:")
    for out_dir in output_dirs:
        print(f"  - {out_dir / legal_graph_name}")
        print(f"  - {out_dir / petition_graph_name}")
        print(f"  - {out_dir / comparison_graph_name}")
        print(f"  - {out_dir / summary_name}")


if __name__ == "__main__":
    main()
