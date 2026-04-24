from __future__ import annotations

import argparse
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass
class Transaction:
    dt: datetime
    amount: int
    recipient: str


def _read_text_with_fallbacks(file_path: Path) -> str:
    encodings = ("utf-8", "utf-8-sig", "utf-16", "latin-1")
    for enc in encodings:
        try:
            return file_path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Unable to decode {file_path}")


def _extract_transaction_block(text: str) -> str:
    pattern = (
        r"Date\s+Amount\s+Where\s+the\s+Amount\s+Was\s+Spent"
        r"(?P<body>.*?)"
        r"This\s+table\s+clearly\s+demonstrates"
    )
    match = re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return text
    return match.group("body")


def extract_transactions(text: str) -> List[Transaction]:
    block = _extract_transaction_block(text)
    compact = re.sub(r"\s+", " ", block)
    row_pattern = (
        r"(?P<date>\d{2}[./]\d{2}[./]\d{4})\s+"
        r"Rs\.?\s*(?P<amount>[\d,]+)\s*/-\s+"
        r"(?P<recipient>.*?)(?=(?:\d{2}[./]\d{2}[./]\d{4}\s+Rs)|$)"
    )

    transactions: List[Transaction] = []
    for match in re.finditer(row_pattern, compact, flags=re.IGNORECASE):
        date_str = match.group("date").replace("/", ".")
        dt = datetime.strptime(date_str, "%d.%m.%Y")
        amount = int(match.group("amount").replace(",", ""))
        recipient = re.sub(r"\s+", " ", match.group("recipient")).strip(" .;")
        transactions.append(Transaction(dt=dt, amount=amount, recipient=recipient))
    return sorted(transactions, key=lambda t: t.dt)


def extract_year_density(text: str) -> Counter:
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", text)
    counts = Counter(int(y) for y in years)
    return Counter(dict(sorted(counts.items())))


def plot_financial_outflow(transactions: List[Transaction], save_path: Path) -> None:
    if not transactions:
        raise ValueError("No transaction data found to plot financial outflow graph.")

    x_labels = [t.dt.strftime("%d-%b-%Y") for t in transactions]
    amounts = [t.amount for t in transactions]

    plt.figure(figsize=(12, 6))
    bars = plt.bar(x_labels, amounts)
    plt.title("Alleged Financial Outflow Timeline (Para 16)")
    plt.xlabel("Transaction Date")
    plt.ylabel("Amount (INR)")
    plt.xticks(rotation=45, ha="right")

    max_amount = max(amounts)
    for bar, amount in zip(bars, amounts):
        if amount >= (0.12 * max_amount):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{amount:,}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def plot_event_density(year_density: Counter, save_path: Path) -> None:
    if not year_density:
        raise ValueError("No year-level event data found to plot event density graph.")

    years = list(year_density.keys())
    counts = list(year_density.values())

    plt.figure(figsize=(10, 5))
    plt.plot(years, counts, marker="o", linewidth=2)
    plt.title("Chronology Signal by Year (Date/Year Mentions)")
    plt.xlabel("Year")
    plt.ylabel("Mentions in Draft")
    plt.grid(alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(save_path, dpi=220)
    plt.close()


def save_to_all_targets(file_name: str, source_path: Path, targets: List[Path]) -> List[Path]:
    saved_paths: List[Path] = []
    for out_dir in targets:
        out_dir.mkdir(parents=True, exist_ok=True)
        destination = out_dir / file_name
        destination.write_bytes(source_path.read_bytes())
        saved_paths.append(destination)
    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot petition report graphs from a markdown draft.")
    parser.add_argument(
        "--input",
        type=str,
        default="Saroj Khubele.md",
        help="Path to petition draft markdown file (default: Saroj Khubele.md).",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    draft_path = Path(args.input)
    if not draft_path.is_absolute():
        draft_path = project_root / draft_path

    if not draft_path.exists():
        raise FileNotFoundError(f"Draft file not found: {draft_path}")

    text = _read_text_with_fallbacks(draft_path)
    transactions = extract_transactions(text)
    year_density = extract_year_density(text)

    tmp_dir = project_root / "Backend" / "storage" / "reports" / "graphs" / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tmp_financial = tmp_dir / "petition_financial_outflow.png"
    tmp_timeline = tmp_dir / "petition_event_density_by_year.png"

    plot_financial_outflow(transactions, tmp_financial)
    plot_event_density(year_density, tmp_timeline)

    output_dirs = [
        project_root / "Backend" / "storage" / "reports" / "graphs",
        project_root / "Frontend" / "public" / "reports" / "graphs",
    ]

    saved_financial = save_to_all_targets(tmp_financial.name, tmp_financial, output_dirs)
    saved_timeline = save_to_all_targets(tmp_timeline.name, tmp_timeline, output_dirs)

    print("Graph 1: Alleged Financial Outflow Timeline (Para 16)")
    for p in saved_financial:
        print(f"  saved -> {p}")

    print("Graph 2: Chronology Signal by Year (Date/Year Mentions)")
    for p in saved_timeline:
        print(f"  saved -> {p}")


if __name__ == "__main__":
    main()
