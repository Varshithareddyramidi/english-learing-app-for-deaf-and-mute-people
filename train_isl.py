import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split

class ISLBiLSTM(nn.Module):
    def __init__(self, input_size=3, hidden_size=64, num_layers=2, num_classes=35):
        super(ISLBiLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers, 
            batch_first=True, 
            bidirectional=True
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :] # Take the output of the final timestep
        out = self.fc(out)
        return out

def train_bilstm():
    print("Loading landmark data...")
    data = torch.load("isl_landmarks.pt", weights_only=True)
    X = data["X"]
    y = data["y"]
    classes = data["classes"]
    
    num_classes = len(classes)
    print(f"Training BiLSTM on {len(y)} sequences across {num_classes} classes.")
    
    dataset = TensorDataset(X, y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ISLBiLSTM(input_size=3, hidden_size=64, num_layers=2, num_classes=num_classes).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 40
    print(f"Beginning training on {device}...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for sequences, labels in train_loader:
            sequences, labels = sequences.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        if (epoch+1) % 5 == 0:
            # Validate
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for seqs, labels in val_loader:
                    seqs, labels = seqs.to(device), labels.to(device)
                    outputs = model(seqs)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            val_acc = 100 * correct / total
            print(f"Epoch [{epoch+1}/{epochs}] | Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}%")

    # The backend UI script expects a dictionary holding state and metadata
    state = {
        "model_state": model.state_dict(),
        "input_size": 3,
        "hidden_size": 64,
        "num_layers": 2,
        "num_classes": num_classes,
        "classes": classes
    }
    torch.save(state, "bilstm_isl.pt")
    print("✅ Model trained and saved as bilstm_isl.pt")

if __name__ == "__main__":
    train_bilstm()
