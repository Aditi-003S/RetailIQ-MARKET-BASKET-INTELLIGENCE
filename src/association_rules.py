
from mlxtend.frequent_patterns import association_rules


def generate_association_rules(
    itemsets,
    min_confidence=0.30
):

    if itemsets.empty:
        return itemsets.copy()

    rules = association_rules(
        itemsets,
        metric="confidence",
        min_threshold=min_confidence
    )

    return rules


def filter_strong_rules(
    rules,
    min_support=0.01,
    min_confidence=0.30,
    min_lift=1.0
):

    if rules.empty:
        return rules.copy()

    strong_rules = rules[
        (rules["support"] >= min_support) &
        (rules["confidence"] >= min_confidence) &
        (rules["lift"] >= min_lift)
    ].copy()

    return strong_rules.sort_values(
        by="lift",
        ascending=False
    ).reset_index(drop=True)

