import pandas as pd
import numpy as np
import time
import cProfile
import pstats
from io import StringIO

# Optimized pandas workflow
def optimized_pandas_workflow():
    # 1. Read file once and cache
    df = pd.read_csv('Car_Data.csv')
    
    # 2. Vectorize price categorization using pd.cut()
    price_bins = [-float('inf'), 20000, 50000, float('inf')]
    price_labels = ['Low', 'Medium', 'High']
    df['Price_Category'] = pd.cut(df['Price'], bins=price_bins, labels=price_labels)
    
    # 3. Vectorize year categorization using np.select()
    year_conditions = [
        df['Year'] < 2000,
        df['Year'] < 2010,
        df['Year'] >= 2010
    ]
    year_choices = ['Old', 'Mid', 'New']
    df['Year_Category'] = np.select(year_conditions, year_choices, default='Unknown')
    
    # 4. Vectorize mileage categorization using pd.cut()
    mileage_bins = [-float('inf'), 50000, 100000, float('inf')]
    mileage_labels = ['Low', 'Medium', 'High']
    df['Mileage_Category'] = pd.cut(df['Mileage'], bins=mileage_bins, labels=mileage_labels)
    
    # 5. Efficient brand analysis using groupby and agg once
    brand_agg = df.groupby('Brand').agg(
        avg_price=('Price', 'mean'),
        count=('Price', 'size'),
        avg_mileage=('Mileage', 'mean')
    ).reset_index()
    
    # Convert to dictionary if needed
    brand_stats = brand_agg.set_index('Brand').to_dict('index')
    
    # 6. Single groupby with multiple aggregations
    stats_df = df.groupby('Brand').agg(
        price_mean=('Price', 'mean'),
        price_min=('Price', 'min'),
        price_max=('Price', 'max'),
        mileage_mean=('Mileage', 'mean'),
        mileage_min=('Mileage', 'min'),
        mileage_max=('Mileage', 'max'),
        year_mean=('Year', 'mean'),
        year_min=('Year', 'min'),
        year_max=('Year', 'max')
    ).reset_index()
    
    # 7. Vectorize string concatenation
    df['Description'] = df['Brand'] + ' ' + df['Model'] + ' from ' + df['Year'].astype(str)
    
    # 8. Vectorize expensive flag calculation using merge
    brand_avg_prices = brand_agg[['Brand', 'avg_price']]
    df_with_avg = pd.merge(df, brand_avg_prices, on='Brand', how='left')
    df['Is_Expensive'] = df_with_avg['Price'] > (df_with_avg['avg_price'] * 1.2)
    
    # Clean up temporary column
    df = df.drop(columns=['avg_price'], errors='ignore')
    
    return df, stats_df, brand_stats

# Run with profiling
if __name__ == "__main__":
    # Profile the optimized function
    profiler = cProfile.Profile()
    profiler.enable()
    
    start_time = time.perf_counter()
    df_result_opt, merged_result_opt, stats_opt = optimized_pandas_workflow()
    end_time = time.perf_counter()
    
    profiler.disable()
    
    print(f"Optimized execution time: {end_time - start_time:.3f} seconds")
    
    # Print profiling results
    stream = StringIO()
    ps = pstats.Stats(profiler, stream=stream).sort_stats('cumulative')
    ps.print_stats(20)
    print("\nTop 20 time-consuming functions (optimized):")
    print(stream.getvalue())