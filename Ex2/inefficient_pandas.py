import pandas as pd
import numpy as np
import time
import cProfile
import pstats
from io import StringIO

# Simulating a slow pandas workflow
def inefficient_pandas_workflow():
    # 1. Repeated file reading
    df_list = []
    for i in range(5):  # Unnecessarily reading multiple times
        df = pd.read_csv('Car_Data.csv')
        df_list.append(df)
    
    # Use the last one
    df = df_list[-1]
    
    # 2. Inefficient loops with .apply() for simple operations
    def categorize_price(price):
        if price < 20000:
            return 'Low'
        elif price < 50000:
            return 'Medium'
        else:
            return 'High'
    
    df['Price_Category'] = df['Price'].apply(categorize_price)
    
    # 3. Another inefficient .apply() for year categorization
    def categorize_year(year):
        if year < 2000:
            return 'Old'
        elif year < 2010:
            return 'Mid'
        else:
            return 'New'
    
    df['Year_Category'] = df['Year'].apply(categorize_year)
    
    # 4. Loop to calculate something that could be vectorized
    mileage_categories = []
    for idx, row in df.iterrows():
        if row['Mileage'] < 50000:
            mileage_categories.append('Low')
        elif row['Mileage'] < 100000:
            mileage_categories.append('Medium')
        else:
            mileage_categories.append('High')
    
    df['Mileage_Category'] = mileage_categories
    
    # 5. Inefficient brand analysis using loops
    brand_stats = {}
    for brand in df['Brand'].unique():
        brand_df = df[df['Brand'] == brand]
        brand_stats[brand] = {
            'avg_price': brand_df['Price'].mean(),
            'count': len(brand_df),
            'avg_mileage': brand_df['Mileage'].mean()
        }
    
    # 6. Create multiple small DataFrames and merge them inefficiently
    price_stats = df.groupby('Brand')['Price'].agg(['mean', 'min', 'max']).reset_index()
    mileage_stats = df.groupby('Brand')['Mileage'].agg(['mean', 'min', 'max']).reset_index()
    year_stats = df.groupby('Brand')['Year'].agg(['mean', 'min', 'max']).reset_index()
    
    # Multiple merges
    merged_df = pd.merge(price_stats, mileage_stats, on='Brand', how='outer')
    merged_df = pd.merge(merged_df, year_stats, on='Brand', how='outer')
    
    # 7. Another inefficient operation with .apply() for string concatenation
    def create_description(row):
        return f"{row['Brand']} {row['Model']} from {row['Year']}"
    
    df['Description'] = df.apply(create_description, axis=1)
    
    # 8. Loop to flag expensive cars
    expensive_flags = []
    for idx, row in df.iterrows():
        brand_avg = brand_stats.get(row['Brand'], {}).get('avg_price', 0)
        expensive_flags.append(row['Price'] > brand_avg * 1.2)
    
    df['Is_Expensive'] = expensive_flags
    
    return df, merged_df, brand_stats

# Run with profiling
if __name__ == "__main__":
    # Profile the function
    profiler = cProfile.Profile()
    profiler.enable()
    
    start_time = time.perf_counter()
    df_result, merged_result, stats = inefficient_pandas_workflow()
    end_time = time.perf_counter()
    
    profiler.disable()
    
    print(f"Original execution time: {end_time - start_time:.3f} seconds")
    
    # Print profiling results
    stream = StringIO()
    ps = pstats.Stats(profiler, stream=stream).sort_stats('cumulative')
    ps.print_stats(20)
    print("\nTop 20 time-consuming functions (original):")
    print(stream.getvalue())