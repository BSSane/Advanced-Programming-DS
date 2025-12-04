# heart_etl_fixed.py
import pandas as pd
import numpy as np
import time
import os
from pathlib import Path
import cProfile
import pstats
import io

def profile_etl(func):
    """Profiling decorator"""
    def wrapper(*args, **kwargs):
        print(f"\nProfiling {func.__name__}...")
        profiler = cProfile.Profile()
        profiler.enable()
        
        result = func(*args, **kwargs)
        
        profiler.disable()
        
        # Save profile results
        profile_file = f"profile_{func.__name__}.txt"
        with open(profile_file, 'w') as f:
            ps = pstats.Stats(profiler, stream=f)
            ps.sort_stats('cumulative')
            ps.print_stats(20)
        
        # Print summary
        s = io.StringIO()
        ps = pstats.Stats(profiler, stream=s)
        ps.sort_stats('cumulative')
        ps.print_stats(10)
        
        print("\nTop 10 bottlenecks:")
        print(s.getvalue())
        print(f"Full profile saved to {profile_file}")
        
        return result
    return wrapper

@profile_etl
def optimized_heart_etl():

    start_time = time.time()
    
    # FIX 1: Correct file loading with validation
    if not os.path.exists('heart.csv'):
        raise FileNotFoundError("heart.csv not found!")
    
    df = pd.read_csv('heart.csv')
    print(f"1. Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # FIX 2: Data validation
    print("\n2. Data validation:")
    print(f"   Missing values: {df.isnull().sum().sum()}")
    print(f"   Duplicates: {df.duplicated().sum()}")
    
    # FIX 3: Correct column names
    df.columns = [col.strip() for col in df.columns]
    
    if 'RestingBP' in df.columns:
        df['BP_Level'] = pd.cut(
            df['RestingBP'],
            bins=[0, 120, 140, 300],
            labels=['Normal', 'Elevated', 'High']
        )
    
    # FIX 4: Vectorized categorical encoding
    df['Sex_Code'] = df['Sex'].map({'M': 1, 'F': 0})
    df['ExerciseAngina_Code'] = df['ExerciseAngina'].map({'Y': 1, 'N': 0})
    
    # FIX 5: Correct groupby logic
    age_stats = df.groupby('Sex').agg({
        'Age': ['mean', 'median'],
        'Cholesterol': 'mean'
    }).round(2)
    
    age_stats.columns = ['_'.join(col).strip() for col in age_stats.columns.values]
    
    # FIX 6: Efficient filtering with vectorization
    high_risk_mask = (df['Age'] > 50) & (df['Cholesterol'] > 250)
    high_risk_df = df[high_risk_mask].copy()
    
    # FIX 7: Proper column dropping
    columns_to_keep = [col for col in df.columns if col not in ['RestingECG', 'Oldpeak']]
    df = df[columns_to_keep]
    
    # FIX 8: Handle missing values with correct dtype
    if df['Cholesterol'].isnull().any():
        median_chol = df['Cholesterol'].median()
        df['Cholesterol'] = df['Cholesterol'].fillna(median_chol)
    
    # FIX 9: Create derived features
    df['Risk_Score'] = (
        (df['Age'] > 50).astype(int) +
        (df['RestingBP'] > 140).astype(int) +
        (df['Cholesterol'] > 200).astype(int) +
        df['FastingBS'] +
        df['ExerciseAngina_Code'] * 2
    )
    
    # FIX 10: Optimize data types
    initial_memory = df.memory_usage(deep=True).sum() / 1024
    
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = df[col].astype('category')
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], downcast='float')
    
    final_memory = df.memory_usage(deep=True).sum() / 1024
    
    # FIX 11: Create output directory
    output_dir = Path('etl_output')
    output_dir.mkdir(exist_ok=True)
    
    # FIX 12: Efficient CSV output
    output_file = output_dir / 'heart_processed.csv'
    df.to_csv(output_file, index=False)
    
    # Save statistics
    stats_file = output_dir / 'summary_statistics.csv'
    age_stats.to_csv(stats_file)
    
    end_time = time.time()
    elapsed = end_time - start_time
    
    print(f"\n3. Processing completed in {elapsed:.2f} seconds")
    print(f"   Final shape: {df.shape}")
    print(f"   Memory saved: {initial_memory - final_memory:.1f} KB ({(1-final_memory/initial_memory)*100:.1f}%)")
    print(f"   Output saved to: {output_file}")
    
    print("\n4. Summary statistics:")
    print(age_stats)
    
    print(f"\n5. High-risk patients: {len(high_risk_df)}")
    
    return df, elapsed, output_file

if __name__ == "__main__":
    try:
        result_df, elapsed_time, output_path = optimized_heart_etl()
        print(f"\n Optimized pipeline completed successfully!")
        print(f" Time: {elapsed_time:.2f}s")
        print(f" Output: {output_path}")
    except Exception as e:
        print(f"\n Error: {e}")
        import traceback
        traceback.print_exc()