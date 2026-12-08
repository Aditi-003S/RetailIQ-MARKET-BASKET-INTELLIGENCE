
def preprocess_transactions(transactions):

    cleaned_transactions = []

    for basket in transactions:

        # Skip invalid or empty baskets
        if not isinstance(basket, (list, tuple, set)):
            continue

        # Normalize product names
        cleaned_basket = sorted(set(
            str(item).strip().lower()
            for item in basket
            if item is not None and str(item).strip()
        ))

        # Preserve separate receipts
        if cleaned_basket:
            cleaned_transactions.append(
                cleaned_basket
            )

    return cleaned_transactions
