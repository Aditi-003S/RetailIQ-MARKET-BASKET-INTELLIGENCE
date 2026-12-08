
from mlxtend.frequent_patterns import (
    apriori,
    fpgrowth
)


def mine_itemsets(
    basket_df,
    algorithm="fpgrowth",
    min_support=0.01,
    max_len=3
):

    if algorithm.lower() == "apriori":

        itemsets = apriori(
            basket_df,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len
        )

    elif algorithm.lower() == "fpgrowth":

        itemsets = fpgrowth(
            basket_df,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len
        )

    else:

        raise ValueError(
            "Algorithm must be apriori or fpgrowth"
        )

    return itemsets
