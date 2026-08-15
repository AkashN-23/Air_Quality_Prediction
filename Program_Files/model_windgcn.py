import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import time

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# =========================================================================
# 1. PyTorch Wind-GCN Layer Definition
# =========================================================================
class WindGCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(WindGCNLayer, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.zeros_(self.bias)
        
    def forward(self, x, adj):
        # x: [B, N, F], adj: [B, N, N]
        eye = torch.eye(adj.size(1), device=adj.device).unsqueeze(0)
        adj_tilde = adj + eye
        
        deg = torch.sum(adj_tilde, dim=-1) # [B, N]
        deg_inv_sqrt = torch.pow(deg + 1e-6, -0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.
        deg_mat = torch.diag_embed(deg_inv_sqrt) # [B, N, N]
        
        adj_norm = torch.bmm(torch.bmm(deg_mat, adj_tilde), deg_mat) # [B, N, N]
        
        support = torch.matmul(x, self.weight) # [B, N, out_features]
        output = torch.bmm(adj_norm, support) + self.bias # [B, N, out_features]
        return torch.relu(output)

# =========================================================================
# 2. PyTorch WindGCN-GRU Sequential Architecture
# =========================================================================
class WindGCN_GRU(nn.Module):
    def __init__(self, in_features, gcn_hidden, gru_hidden, num_nodes, forecast_horizon):
        super(WindGCN_GRU, self).__init__()
        self.num_nodes = num_nodes
        self.forecast_horizon = forecast_horizon
        
        self.gcn = WindGCNLayer(in_features, gcn_hidden)
        self.gru = nn.GRU(input_size=gcn_hidden * num_nodes, hidden_size=gru_hidden, num_layers=2, batch_first=True)
        self.fc_out = nn.Linear(gru_hidden, forecast_horizon * num_nodes)
        
    def forward(self, x_seq, a_seq):
        batch_size, seq_len, num_nodes, _ = x_seq.shape
        
        gcn_outputs = []
        for t in range(seq_len):
            x_t = x_seq[:, t, :, :] # [B, N, F]
            a_t = a_seq[:, t, :, :] # [B, N, N]
            h_spatial = self.gcn(x_t, a_t) # [B, N, gcn_hidden]
            h_flat = h_spatial.view(batch_size, -1) # [B, N * gcn_hidden]
            gcn_outputs.append(h_flat.unsqueeze(1))
            
        gcn_seq = torch.cat(gcn_outputs, dim=1) # [B, T, N * gcn_hidden]
        
        gru_out, _ = self.gru(gcn_seq) # [B, T, gru_hidden]
        last_hidden = gru_out[:, -1, :] # [B, gru_hidden]
        
        out_flat = self.fc_out(last_hidden) # [B, horizon * N]
        out = out_flat.view(batch_size, self.forecast_horizon, self.num_nodes, 1) # [B, horizon, N, 1]
        return out

if __name__ == '__main__':
    print("Loading PyTorch Graph Dataset...")
    X = dataset['X'].to(torch.float32)
    Y = dataset['Y'].to(torch.float32)
    A = dataset['A'].to(torch.float32)

    num_samples, seq_len, num_nodes, in_features = X.shape
    out_horizon = Y.shape[1]

    X_mean = X.mean(dim=(0, 1, 2), keepdim=True)
    X_std = X.std(dim=(0, 1, 2), keepdim=True) + 1e-6
    X_norm = (X - X_mean) / X_std

    Y_mean = Y.mean(dim=(0, 1, 2), keepdim=True)
    Y_std = Y.std(dim=(0, 1, 2), keepdim=True) + 1e-6
    Y_norm = (Y - Y_mean) / Y_std

    train_size = int(0.8 * num_samples)
    val_size = int(0.1 * num_samples)

    X_train, Y_train, A_train = X_norm[:train_size], Y_norm[:train_size], A[:train_size]
    X_val, Y_val, A_val = X_norm[train_size:train_size+val_size], Y_norm[train_size:train_size+val_size], A[train_size:train_size+val_size]

    train_dataset = TensorDataset(X_train, Y_train, A_train)
    val_dataset = TensorDataset(X_val, Y_val, A_val)

    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    gcn_hidden = 32
    gru_hidden = 64
    model = WindGCN_GRU(in_features=in_features, gcn_hidden=gcn_hidden, gru_hidden=gru_hidden, 
                        num_nodes=num_nodes, forecast_horizon=out_horizon)

    optimizer = optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    criterion = nn.MSELoss()

    epochs = 30
    train_losses, val_losses = [], []
    best_val_loss = float('inf')

    print("Starting Model Training over 30 Epochs...")
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        running_train_loss = 0.0
        for bx, by, ba in train_loader:
            optimizer.zero_grad()
            pred = model(bx, ba)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()
            running_train_loss += loss.item() * bx.size(0)
            
        epoch_train_loss = running_train_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)
        
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for bx, by, ba in val_loader:
                pred = model(bx, ba)
                val_loss = criterion(pred, by)
                running_val_loss += val_loss.item() * bx.size(0)
                
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), "model_windgcn.pt")
            
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1:02d}/{epochs}] - Train Loss: {epoch_train_loss:.5f} | Val Loss: {epoch_val_loss:.5f}")

    print(f"Training Complete in {time.time() - start_time:.2f}s! Best Val Loss: {best_val_loss:.5f}")
