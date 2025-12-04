import pandas as pd
import numpy as np
import time

# Load heart data
df = pd.read_csv('heart.csv')
print(f"Original data shape: {df.shape}")

# Convert to numpy for processing
data = df.values
print(f"Numpy array shape: {data.shape}")

def slow_numpy_etl(data):
    start_time = time.time()
    
    print("\n1. SLOW: Cleaning data with Python loops...")
    # BOTTLENECK 1: Loop through all elements
    cleaned_data = data.copy()
    n_rows, n_cols = cleaned_data.shape
    
    for i in range(n_rows):
        for j in range(n_cols):
            # Check if value is missing (NaN or 0 for Cholesterol)
            if (isinstance(cleaned_data[i, j], float) and 
                (np.isnan(cleaned_data[i, j]) or cleaned_data[i, j] == 0)):
                # Replace with column mean (very inefficient)
                col_values = cleaned_data[:, j]
                numeric_values = []
                for val in col_values:
                    if isinstance(val, (int, float)) and not np.isnan(val) and val != 0:
                        numeric_values.append(val)
                if numeric_values:
                    col_mean = np.mean(numeric_values)
                    cleaned_data[i, j] = col_mean
                else:
                    cleaned_data[i, j] = 0
    
    print("2. SLOW: Manual normalization column by column...")
    # BOTTLENECK 2: Manual normalization
    normalized_data = np.zeros_like(cleaned_data, dtype=float)
    
    for j in range(n_cols):
        col = cleaned_data[:, j]
        # Try to convert to float
        float_col = []
        for val in col:
            try:
                float_val = float(val)
                float_col.append(float_val)
            except:
                float_col.append(0)
        
        float_col = np.array(float_col)
        col_min = float_col.min()
        col_max = float_col.max()
        
        if col_max > col_min:
            for i in range(n_rows):
                normalized_data[i, j] = (float_col[i] - col_min) / (col_max - col_min)
    
    print("3. SLOW: Computing statistics row by row...")
    # BOTTLENECK 3: Row-wise statistics with loops
    stats = []
    for i in range(n_rows):
        row = normalized_data[i, :]
        row_stats = {
            'row_mean': 0,
            'row_std': 0,
            'row_min': 0,
            'row_max': 0,
            'nonzero_count': 0
        }
        
        # Calculate mean
        sum_val = 0
        count = 0
        for val in row:
            if isinstance(val, (int, float)) and not np.isnan(val):
                sum_val += val
                count += 1
        if count > 0:
            row_stats['row_mean'] = sum_val / count
        
        # Calculate std (very inefficient)
        if count > 0:
            variance_sum = 0
            for val in row:
                if isinstance(val, (int, float)) and not np.isnan(val):
                    variance_sum += (val - row_stats['row_mean']) ** 2
            row_stats['row_std'] = np.sqrt(variance_sum / count)
        
        # Find min and max
        min_val = float('inf')
        max_val = float('-inf')
        for val in row:
            if isinstance(val, (int, float)) and not np.isnan(val):
                if val < min_val:
                    min_val = val
                if val > max_val:
                    max_val = val
        
        row_stats['row_min'] = min_val if min_val != float('inf') else 0
        row_stats['row_max'] = max_val if max_val != float('-inf') else 0
        
        # Count non-zero
        nonzero = 0
        for val in row:
            if isinstance(val, (int, float)) and val != 0 and not np.isnan(val):
                nonzero += 1
        row_stats['nonzero_count'] = nonzero
        
        stats.append(row_stats)
    
    print("4. SLOW: Saving data inefficiently...")
    # BOTTLENECK 4: Inefficient saving
    with open('heart_processed_slow.txt', 'w') as f:
        for i in range(n_rows):
            row_str = ','.join(str(x) for x in normalized_data[i, :])
            f.write(row_str + '\n')
    
    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"\nSlow ETL completed in {elapsed:.2f} seconds")
    print(f"Processed {n_rows} rows, {n_cols} columns")
    
    return elapsed, normalized_data.shape

# Run slow ETL
slow_time, output_shape = slow_numpy_etl(data)
print(f"Output shape: {output_shape}")