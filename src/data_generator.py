
import random
import pandas as pd


PRODUCTS = [
    "milk",
    "bread",
    "butter",
    "eggs",
    "cheese",
    "coffee",
    "sugar",
    "tea",
    "rice",
    "wheat",
    "chips",
    "soda",
    "biscuits",
    "chocolate",
    "noodles",
    "soap",
    "shampoo",
    "toothpaste"
]


# Common supermarket purchasing patterns
PATTERNS = [
    ["milk", "bread", "butter"],
    ["bread", "eggs"],
    ["coffee", "sugar"],
    ["chips", "soda"],
    ["rice", "wheat"],
    ["milk", "biscuits"],
    ["tea", "sugar"],
    ["noodles", "chips"],
    ["bread", "cheese"],
    ["milk", "eggs"]
]


def generate_transactions(n=5000, seed=42):

    random.seed(seed)

    transactions = []

    for i in range(n):

        # Generate a common purchasing pattern
        if random.random() < 0.65:

            basket = random.choice(
                PATTERNS
            ).copy()

        else:

            basket = random.sample(
                PRODUCTS,
                random.randint(2, 6)
            )

        # Occasionally add another product
        if random.random() < 0.30:

            basket.append(
                random.choice(PRODUCTS)
            )

        transactions.append({
            "transaction_id": i + 1,
            "items": basket
        })

    return pd.DataFrame(transactions)


if __name__ == "__main__":

    df = generate_transactions(5000)

    print("Dataset generated successfully!")
    print("Total transactions:", len(df))

    print("\nSample transactions:")

    print(df.head())

