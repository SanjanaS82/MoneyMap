import pandas as pd
print(pd.read_csv('data/transactions_cleaned.csv').head().to_string(index=False))
