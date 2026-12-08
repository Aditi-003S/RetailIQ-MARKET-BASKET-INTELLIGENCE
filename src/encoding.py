
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder


def encode_transactions(transactions):

    encoder = TransactionEncoder()

    encoded_array = encoder.fit(
        transactions
    ).transform(transactions)

    basket_df = pd.DataFrame(
        encoded_array,
        columns=encoder.columns_
    )

    return basket_df

