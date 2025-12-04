import pandas as pd
from inefficient_pandas import inefficient_pandas_workflow
from optimized_pandas import optimized_pandas_workflow

# Run both versions
df_orig, merged_orig, stats_orig = inefficient_pandas_workflow()
df_opt, merged_opt, stats_opt = optimized_pandas_workflow()

print("Verification of Results:")
print(f"Original DF shape: {df_orig.shape}")
print(f"Optimized DF shape: {df_opt.shape}")
print(f"Shapes match: {df_orig.shape == df_opt.shape}")
print()

# Check column matches
print("Column-wise verification:")
for col in ['Price_Category', 'Year_Category', 'Mileage_Category']:
    match = (df_orig[col] == df_opt[col]).all()
    print(f"{col}: {match}")