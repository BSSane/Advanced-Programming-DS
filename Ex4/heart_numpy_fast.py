import pandas as pd
import numpy as np
import time

# Load heart data
df = pd.read_csv('heart.csv')
print(f"Original data shape: {df.shape}")

# Separate numeric and categorical data
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

print(f"\nNumeric columns: {len(numeric_cols)}")
print(f"Categorical columns: {len(categorical_cols)}")

# Convert numeric data to numpy
numeric_data = df[numeric_cols].values
print(f"\nNumeric data shape: {numeric_data.shape}")

def fast_numpy_etl(data):
    start_time = time.time()
    
    print("\n1. FAST: Vectorized data cleaning...")
    # OPTIMIZATION 1: Vectorized operations
    cleaned_data = data.copy().astype(float)
    
    # Handle zeros and missing values
    # Replace zeros in Cholesterol with column mean (excluding zeros)
    chol_col_idx = numeric_cols.index('Cholesterol') if 'Cholesterol' in numeric_cols else -1
    if chol_col_idx >= 0:
        chol_col = cleaned_data[:, chol_col_idx]
        zero_mask = chol_col == 0
        if zero_mask.any():
            non_zero_mean = chol_col[~zero_mask].mean()
            cleaned_data[zero_mask, chol_col_idx] = non_zero_mean
    
    # Replace any remaining NaN with column means
    col_means = np.nanmean(cleaned_data, axis=0)
    nan_mask = np.isnan(cleaned_data)
    row_idx, col_idx = np.where(nan_mask)
    cleaned_data[row_idx, col_idx] = col_means[col_idx]
    
    print("2. FAST: Vectorized normalization...")
    # OPTIMIZATION 2: Vectorized normalization using broadcasting
    col_mins = cleaned_data.min(axis=0)
    col_maxs = cleaned_data.max(axis=0)
    col_ranges = col_maxs - col_mins
    col_ranges[col_ranges == 0] = 1  # Avoid division by zero
    
    normalized_data = (cleaned_data - col_mins) / col_ranges
    
    print("3. FAST: Vectorized statistics computation...")
    # OPTIMIZATION 3: Vectorized statistics
    row_means = normalized_data.mean(axis=1)
    row_stds = normalized_data.std(axis=1)
    row_mins = normalized_data.min(axis=1)
    row_maxs = normalized_data.max(axis=1)
    nonzero_counts = (normalized_data != 0).sum(axis=1)
    
    # Combine into structured array
    stats_dtype = np.dtype([
        ('row_mean', 'f8'),
        ('row_std', 'f8'),
        ('row_min', 'f8'),
        ('row_max', 'f8'),
        ('nonzero_count', 'i4')
    ])
    
    stats_array = np.zeros(len(row_means), dtype=stats_dtype)
    stats_array['row_mean'] = row_means
    stats_array['row_std'] = row_stds
    stats_array['row_min'] = row_mins
    stats_array['row_max'] = row_maxs
    stats_array['nonzero_count'] = nonzero_counts
    
    print("4. FAST: Efficient data saving...")
    # OPTIMIZATION 4: Efficient saving with np.savez
    np.savez_compressed(
        'heart_processed_fast.npz',
        data=normalized_data,
        stats=stats_array,
        column_names=numeric_cols
    )
    
    # Also save as CSV with proper formatting
    processed_df = pd.DataFrame(normalized_data, columns=numeric_cols)
    
    # Add categorical columns back
    for col in categorical_cols:
        processed_df[col] = df[col].values
    
    # Add target column
    processed_df['HeartDisease'] = df['HeartDisease'].values
    
    processed_df.to_csv('heart_fully_processed.csv', index=False)
    
    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"\nFast ETL completed in {elapsed:.2f} seconds")
    print(f"Processed {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"\nOutput files created:")
    print(f"  - heart_processed_fast.npz (compressed NumPy format)")
    print(f"  - heart_fully_processed.csv (processed CSV)")
    
    return elapsed, normalized_data.shape, processed_df.shape

# Run fast ETL
fast_time, norm_shape, proc_shape = fast_numpy_etl(numeric_data)

# Load and display results
# Load processed data
loaded = np.load('heart_processed_fast.npz')
print(f"\nLoaded data shape: {loaded['data'].shape}")
print(f"Loaded stats shape: {loaded['stats'].shape}")
print(f"Column names: {loaded['column_names']}")

# Show sample statistics
print("\nFirst 5 rows statistics:")
for i in range(5):
    stats = loaded['stats'][i]
    print(f"Row {i}: mean={stats['row_mean']:.3f}, "
          f"std={stats['row_std']:.3f}, "
          f"min={stats['row_min']:.3f}, "
          f"max={stats['row_max']:.3f}, "
          f"non-zero={stats['nonzero_count']}")

# Compare with slow version
# Estimate slow time (run slow version if needed)
try:
    import heart_numpy_slow
    slow_time = heart_numpy_slow.slow_time
except:
    # Approximate based on dataset size
    n_rows = df.shape[0]
    estimated_slow_time = n_rows * 0.001  # Approximate 1ms per row
    slow_time = estimated_slow_time
    print(f"Note: Using estimated slow time: {slow_time:.2f} seconds")

print(f"Slow ETL time (estimated): {slow_time:8.2f} seconds")
print(f"Fast ETL time (actual):    {fast_time:8.2f} seconds")
print(f"Speedup:                   {slow_time/fast_time:8.2f}x")
print(f"Improvement:               {(1 - fast_time/slow_time)*100:7.1f}%")

# Verify data quality
processed_df = pd.read_csv('heart_fully_processed.csv')
print(f"\nProcessed DataFrame shape: {processed_df.shape}")
print(f"Missing values in processed data: {processed_df.isnull().sum().sum()}")

# Check that all numeric columns are normalized (0-1 range)
numeric_processed = processed_df.select_dtypes(include=[np.number])
if 'HeartDisease' in numeric_processed.columns:
    numeric_processed = numeric_processed.drop('HeartDisease', axis=1)

print(f"\nNormalization check (should be between 0 and 1):")
for col in numeric_processed.columns[:3]:  # Check first 3 columns
    col_min = numeric_processed[col].min()
    col_max = numeric_processed[col].max()
    print(f"  {col:15s}: min={col_min:.3f}, max={col_max:.3f}")