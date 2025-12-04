# heart_etl_buggy.py
import pandas as pd
import numpy as np
import time

def buggy_heart_etl():

    start_time = time.time()
    
    # BUG 1: Wrong file extension
    try:
        df = pd.read_csv('heart.data')  # Should be 'heart.csv'
    except:
        df = pd.read_csv('heart.csv')  # Fallback
    
    print(f"1. Loaded data: {df.shape}")
    
    # BUG 2: Wrong column names (case sensitive)
    if 'restingbp' in df.columns:  # Should be 'RestingBP'
        df['BP_Level'] = pd.cut(df['restingbp'], bins=[0, 120, 140, 300])
    
    # BUG 3: Inefficient categorical encoding with iterrows
    df['Sex_Code'] = 0
    for idx, row in df.iterrows():
        if row['Sex'] == 'M':
            df.at[idx, 'Sex_Code'] = 1
    
    # BUG 4: Logical error - wrong groupby
    age_stats = df.groupby('Sex').agg({
        'Age': 'max',  # Should be mean or median
        'Cholesterol': 'sum'  # Should be mean
    })
    
    # BUG 5: Wrong column dropping
    columns_to_drop = ['RestingECG', 'Oldpeak']
    print(f"   Trying to drop columns: {columns_to_drop}")
    print(f"   Actual columns: {df.columns.tolist()}")
    
    for col in df.columns:
        if col in columns_to_drop:
            df = df.drop(col)  # BUG: Missing axis=1 parameter
            print(f"   Dropped column: {col}")
    
    print("5. Column dropping - DONE")
    
    # BUG 6: Inefficient filtering because age is larger than 50 and Cholesterol greater than 250
    high_risk = pd.DataFrame()
    for idx, row in df.iterrows():
        if row['Age'] > 50 and row['Cholesterol'] > 250:
            high_risk = pd.concat([high_risk, pd.DataFrame([row])])
    
    # BUG 7: Wrong output formatting
    df.to_excel('heart_output.xlsx', index=True)  # Excel is slow
    
    # BUG 8: Missing value handling (wrong dtype) column Cholesterol is numeric
    df['Cholesterol'] = df['Cholesterol'].fillna('unknown')
    
    end_time = time.time()
    
    print(f"\nProcessing time: {end_time - start_time:.2f} seconds")
    print(f"Final shape: {df.shape}")
    print(f"Age stats:\n{age_stats}")
    
    return df, end_time - start_time

if __name__ == "__main__":
    try:
        result, elapsed = buggy_heart_etl()
        print(f"\nBuggy pipeline completed in {elapsed:.2f}s")
    except Exception as e:
        print(f"\nERROR: {e}")
        print("This is expected - the pipeline has bugs!")