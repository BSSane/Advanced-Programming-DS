import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv('heart.csv')
print("HEART DISEASE NEURAL NETWORK CLASSIFIER")
print(f"Dataset shape: {df.shape}")

# Prepare features and target
X = df.drop('HeartDisease', axis=1)
y = df['HeartDisease'].values

# Identify column types
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()

print(f"\nCategorical columns: {categorical_cols}")
print(f"Numerical columns: {numerical_cols}")

# Create preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)
    ])

# Preprocess data
X_processed = preprocessor.fit_transform(X)
input_size = X_processed.shape[1]

print(f"\nProcessed features shape: {X_processed.shape}")
print(f"Input size for neural network: {input_size}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42, stratify=y
)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

print(f"\nTraining set: {X_train_tensor.shape}")
print(f"Testing set: {X_test_tensor.shape}")

# FIXED NEURAL NETWORK
class HeartDiseaseNN(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(32, 16),
            nn.ReLU(),
            
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.network(x)

# Initialize model
model = HeartDiseaseNN(input_size)
print(f"\nModel architecture:")
print(model)

# Loss and optimizer
criterion = nn.BCELoss()  # Binary Cross Entropy Loss
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10)

# Training parameters
n_epochs = 200
batch_size = 32
n_samples = X_train_tensor.shape[0]

# Training history
train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []

print("\nStarting training...")
for epoch in range(n_epochs):
    model.train()
    
    # Mini-batch training
    indices = torch.randperm(n_samples)
    epoch_loss = 0
    
    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        batch_indices = indices[start_idx:end_idx]
        
        X_batch = X_train_tensor[batch_indices]
        y_batch = y_train_tensor[batch_indices]
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        epoch_loss += loss.item()
    
    # Average loss for the epoch
    avg_train_loss = epoch_loss / (n_samples / batch_size)
    train_losses.append(avg_train_loss)
    
    # Validation
    model.eval()
    with torch.no_grad():
        # Test loss
        test_outputs = model(X_test_tensor)
        test_loss = criterion(test_outputs, y_test_tensor)
        test_losses.append(test_loss.item())
        
        # Calculate accuracies
        train_preds = (model(X_train_tensor) > 0.5).float()
        train_acc = (train_preds == y_train_tensor).float().mean()
        
        test_preds = (test_outputs > 0.5).float()
        test_acc = (test_preds == y_test_tensor).float().mean()
        
        train_accuracies.append(train_acc.item())
        test_accuracies.append(test_acc.item())
    
    # Learning rate scheduling
    scheduler.step(test_loss)
    
    if epoch % 20 == 0:
        print(f"Epoch {epoch:3d}/{n_epochs} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Test Loss: {test_loss.item():.4f} | "
              f"Train Acc: {train_acc.item():.4f} | "
              f"Test Acc: {test_acc.item():.4f}")

# Final evaluation
model.eval()
with torch.no_grad():
    final_train_preds = (model(X_train_tensor) > 0.5).float()
    final_test_preds = (model(X_test_tensor) > 0.5).float()
    
    final_train_acc = (final_train_preds == y_train_tensor).float().mean()
    final_test_acc = (final_test_preds == y_test_tensor).float().mean()

print(f"Final Training Accuracy: {final_train_acc.item():.4f} ({final_train_acc.item():.2%})")
print(f"Final Testing Accuracy:  {final_test_acc.item():.4f} ({final_test_acc.item():.2%})")
print(f"Training loss decreased: {train_losses[-1] < train_losses[0]}")
print(f"Goal achieved (>85%): {'✓' if final_test_acc.item() > 0.85 else '✗'}")

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss')
plt.plot(test_losses, label='Test Loss')
plt.title('Training and Test Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label='Train Accuracy')
plt.plot(test_accuracies, label='Test Accuracy')
plt.title('Training and Test Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('heart_nn_training.png', dpi=100, bbox_inches='tight')
print("\nTraining plot saved as 'heart_nn_training.png'")

# Show sample predictions
with torch.no_grad():
    sample_preds = model(X_test_tensor[:10])
    sample_probs = sample_preds.squeeze().numpy()
    sample_labels = y_test_tensor[:10].squeeze().numpy()
    
    for i in range(10):
        pred_class = 1 if sample_probs[i] > 0.5 else 0
        correct = "correct" if pred_class == sample_labels[i] else "wrong"
        print(f"Sample {i+1}: Prob={sample_probs[i]:.3f}, "
              f"Pred={pred_class}, Actual={int(sample_labels[i])} {correct}")

# Save model
torch.save(model.state_dict(), 'heart_disease_nn.pth')
print("\nModel saved as 'heart_disease_nn.pth'")