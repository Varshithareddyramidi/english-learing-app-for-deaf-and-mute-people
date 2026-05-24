import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
from preprocessing import normalize_and_extract_features
import numpy as np

class ResidualBlock(nn.Module):
    def __init__(self, size, dropout=0.2):
        super(ResidualBlock, self).__init__()
        self.fc1 = nn.Linear(size, size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(size, size)

    def forward(self, x):
        identity = x
        out = self.fc1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        return self.relu(out + identity)

class ResidualMLP(nn.Module):
    def __init__(self, input_size=167, hidden_size=256, num_classes=35):
        super(ResidualMLP, self).__init__()
        self.entry = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.block1 = ResidualBlock(hidden_size, dropout=0.3)
        self.block2 = ResidualBlock(hidden_size, dropout=0.3)
        self.block3 = ResidualBlock(hidden_size, dropout=0.3)
        self.classifier = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        x = self.entry(x)
        x = self.relu(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x

def train_mlp():
    print("Loading landmark data...")
    try:
        data = torch.load("isl_landmarks.pt", weights_only=True)
    except TypeError:
        data = torch.load("isl_landmarks.pt")
        
    X_raw = data["X"]
    y = data["y"]
    classes = data["classes"]
    
    num_classes = len(classes)
    print(f"Loaded {len(y)} raw sequences across {num_classes} classes.")
    
    print("Applying preprocessing (normalization + geometric features)...")
    # Apply normalize_and_extract_features
    X_processed = []
    for i in range(len(X_raw)):
        features = normalize_and_extract_features(X_raw[i].numpy())
        X_processed.append(features)
        
    X = torch.tensor(np.array(X_processed), dtype=torch.float32)
    print(f"Extracted feature shape: {X.shape}")
    
    dataset = TensorDataset(X, y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    input_size = X.shape[1]
    hidden_size = 256
    model = ResidualMLP(input_size=input_size, hidden_size=hidden_size, num_classes=num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4) # Added weight decay for regularization
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    epochs = 25
    print(f"Beginning training on {device}...")
    
    best_val_acc = 0.0
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        # Validate every epoch for scheduler
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for feats, labels in val_loader:
                feats, labels = feats.to(device), labels.to(device)
                outputs = model(feats)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_acc = 100 * correct / total
        
        # In ReduceLROnPlateau we need to pass a metric. If mode is 'max', we pass accuracy.
        # But let's just pass accuracy in a safe way if the scheduler gets upset we can use loss.
        # It's usually better to use val_loss for scheduler. 
        # But ReduceLROnPlateau allows val_acc if mode="max".
        try:
             scheduler.step(val_acc)
        except Exception:
             pass
             
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
        if (epoch+1) % 5 == 0:
             print(f"Epoch [{epoch+1}/{epochs}] | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}% | Best: {best_val_acc:.2f}%")

    print(f"Training completed. Best validation accuracy: {best_val_acc:.2f}%")
    
    state = {
        "model_state": model.state_dict(),
        "input_size": input_size,
        "hidden_size": hidden_size,
        "num_classes": num_classes,
        "classes": classes
    }
    torch.save(state, "mlp_isl.pt")
    print("✅ Model trained and saved as mlp_isl.pt")

if __name__ == "__main__":
    train_mlp()
