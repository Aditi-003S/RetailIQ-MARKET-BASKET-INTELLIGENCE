
import time
import pandas as pd

from src.mining import mine_itemsets


def benchmark_algorithms(
    basket_df,
    min_support=0.01,
    max_len=3
):

    results = []

    for algorithm in ["apriori", "fpgrowth"]:

        start_time = time.perf_counter()

        itemsets = mine_itemsets(
            basket_df,
            algorithm=algorithm,
            min_support=min_support,
            max_len=max_len
        )

        execution_time = (
            time.perf_counter() - start_time
        )

        results.append({
            "Algorithm": algorithm,
            "Execution_Time": execution_time,
            "Frequent_Itemsets": len(itemsets)
        })

    return pd.DataFrame(results)

