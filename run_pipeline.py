import argparse
import os
import time
from pathlib import Path

import pandas as pd

from src.association_rules import generate_association_rules, filter_strong_rules
from src.benchmarking import benchmark_algorithms
from src.data_generator import generate_transactions
from src.encoding import encode_transactions
from src.mining import mine_itemsets
from src.preprocessing import preprocess_transactions
from src.recommendation import recommend_products

ROOT = Path(__file__).resolve().parent


def timed_benchmark(basket_df, supports, algorithm):
    rows = []
    for support in supports:
        start = time.perf_counter()
        itemsets = mine_itemsets(basket_df, algorithm=algorithm, min_support=support)
        rows.append((time.perf_counter() - start, len(itemsets)))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Generate and analyze retail transaction baskets.")
    parser.add_argument("--transactions", type=int, default=5000, help="Number of synthetic receipt baskets to generate (default: 5000).")
    parser.add_argument("--support", type=float, default=0.01, help="Minimum itemset support (default: 0.01).")
    parser.add_argument("--confidence", type=float, default=0.30, help="Minimum rule confidence (default: 0.30).")
    args = parser.parse_args()
    if args.transactions < 1:
        parser.error("--transactions must be greater than zero")
    if not 0 < args.support <= 1 or not 0 <= args.confidence <= 1:
        parser.error("--support must be in (0, 1] and --confidence must be in [0, 1]")

    data_dir, output_dir = ROOT / "data", ROOT / "outputs"
    data_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    print(f"\n1. Generating {args.transactions:,} synthetic transactions...")
    frame = generate_transactions(args.transactions)
    frame.to_csv(data_dir / "synthetic_transactions.csv", index=False)
    transactions = preprocess_transactions(frame["items"].tolist())
    print(f"Transactions generated: {len(transactions):,}")

    print("\n2. Encoding baskets...")
    basket_df = encode_transactions(transactions)
    print(f"Encoded matrix: {basket_df.shape[0]:,} receipts × {basket_df.shape[1]:,} products")

    print("\n3. Mining frequent itemsets with FP-Growth...")
    itemsets = mine_itemsets(basket_df, algorithm="fpgrowth", min_support=args.support, max_len=3)
    itemsets.to_csv(output_dir / "frequent_itemsets.csv", index=False)
    print(f"Frequent itemsets: {len(itemsets):,}")

    print("\n4. Generating association rules...")
    rules = generate_association_rules(itemsets, min_confidence=args.confidence)
    strong_rules = filter_strong_rules(rules, min_support=args.support, min_confidence=args.confidence, min_lift=1.0)
    export_rules = strong_rules.copy()
    for column in ("antecedents", "consequents"):
        if column in export_rules:
            export_rules[column] = export_rules[column].apply(lambda values: "|".join(sorted(values)))
    export_rules.to_csv(output_dir / "strong_rules.csv", index=False)
    print(f"Strong rules: {len(strong_rules):,}")

    print("\n5. Comparing Apriori and FP-Growth...")
    benchmark = benchmark_algorithms(basket_df, min_support=args.support)
    benchmark.to_csv(output_dir / "algorithm_comparison.csv", index=False)
    print(benchmark.to_string(index=False))

    print("\n6. Measuring support sensitivity...")
    support_values = [0.05, 0.02, 0.01, 0.005]
    apriori_rows = timed_benchmark(basket_df, support_values, "apriori")
    fpgrowth_rows = timed_benchmark(basket_df, support_values, "fpgrowth")
    pd.DataFrame([{"min_support": value, "apriori_sec": apriori_rows[i][0], "fpgrowth_sec": fpgrowth_rows[i][0], "apriori_itemsets": apriori_rows[i][1], "fpgrowth_itemsets": fpgrowth_rows[i][1]} for i, value in enumerate(support_values)]).to_csv(output_dir / "support_benchmark.csv", index=False)

    print("\n7. Measuring transaction-volume sensitivity...")
    volumes = sorted(set([min(args.transactions, 1000), min(args.transactions, 5000), max(args.transactions, 10000), max(args.transactions, 25000)]))
    volume_rows = []
    for volume in volumes:
        volume_df = encode_transactions(preprocess_transactions(generate_transactions(volume)["items"].tolist()))
        comparison = benchmark_algorithms(volume_df, min_support=args.support)
        result = {row["Algorithm"]: row for _, row in comparison.iterrows()}
        volume_rows.append({"receipts": volume, "apriori_sec": result["apriori"]["Execution_Time"], "fpgrowth_sec": result["fpgrowth"]["Execution_Time"], "apriori_itemsets": int(result["apriori"]["Frequent_Itemsets"]), "fpgrowth_itemsets": int(result["fpgrowth"]["Frequent_Itemsets"])})
    pd.DataFrame(volume_rows).to_csv(output_dir / "size_benchmark.csv", index=False)

    print("\n8. Example recommendations for milk:")
    rec_rules = strong_rules.copy()
    print(recommend_products("milk", rec_rules, top_n=5).to_string(index=False) if not rec_rules.empty else "No matching association rules.")
    print("\nPIPELINE COMPLETED SUCCESSFULLY")
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
