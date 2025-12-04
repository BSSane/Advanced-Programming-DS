import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Load the heart dataset
df = pd.read_csv('heart.csv')
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nTarget distribution:")
print(df['HeartDisease'].value_counts())

# BUG 1: No encoding for categorical variables
X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease']

# BUG 2: Not handling categorical columns
print(f"\nCategorical columns: {X.select_dtypes(include=['object']).columns.tolist()}")

# BUG 3: Scaling before splitting (data leakage!) # ERROR: Can't scale strings!
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# BUG 4: Wrong test size
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

# BUG 5: Wrong solver parameters
model = LogisticRegression(solver='saga', max_iter=50)

# Train
model.fit(X_train, y_train)

# Evaluate
accuracy = model.score(X_test, y_test)
print(f"\nAccuracy: {accuracy:.4f}")