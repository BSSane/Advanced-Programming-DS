import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Load and prepare data
df = pd.read_csv('heart.csv')
print("Dataset shape:", df.shape)

# BUG 1: No encoding for categorical variables
X = df.drop('HeartDisease', axis=1).values  # Will include strings!
y = df['HeartDisease'].values

# BUG 2: No train-test split
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)

# BUGGY NEURAL NETWORK
class BuggyNN(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        # BUG 3: Too few neurons
        self.fc1 = nn.Linear(input_size, 2)
        self.fc2 = nn.Linear(2, 1)
        # BUG 4: No activation functions
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.fc2(x)  # BUG: No activation after fc1
        x = self.sigmoid(x)
        return x

# BUG 5: Wrong input size (includes string columns)
input_size = X.shape[1]
model = BuggyNN(input_size)

# BUG 6: Wrong loss function usage
criterion = nn.MSELoss()  # Should be BCELoss for binary classification
# BUG 7: Learning rate too high
optimizer = optim.SGD(model.parameters(), lr=0.1)

# Training
print("\nStarting training...")
losses = []
for epoch in range(100):
    optimizer.zero_grad()
    
    # Forward pass
    outputs = model(X_tensor)
    
    # BUG 8: Wrong shape - need to unsqueeze
    loss = criterion(outputs, y_tensor)
    
    # Backward pass
    loss.backward()
    optimizer.step()
    
    losses.append(loss.item())
    
    if epoch % 20 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

print(f"\nFinal loss: {losses[-1]:.4f}")
print("Warning: Loss is not decreasing properly!")