
import pandas as pd


def recommend_products(
    product,
    rules,
    top_n=5
):

    product = product.strip().lower()

    recommendations = []

    if rules.empty:
        return pd.DataFrame()

    for _, rule in rules.iterrows():

        if product in rule["antecedents"]:

            for item in rule["consequents"]:

                recommendations.append({
                    "product": item,
                    "support": rule["support"],
                    "confidence": rule["confidence"],
                    "lift": rule["lift"]
                })

    if not recommendations:
        return pd.DataFrame()

    result = pd.DataFrame(
        recommendations
    )

    result = result.groupby("product").agg({
        "support": "max",
        "confidence": "max",
        "lift": "max"
    }).reset_index()

    result["score"] = (
        result["confidence"] * result["lift"]
    )

    return result.sort_values(
        by="score",
        ascending=False
    ).head(top_n).reset_index(drop=True)

