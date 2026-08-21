import torch
import torch.nn.functional as F
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool

# --- Multi-Head AI Architecture ---
class GlobalToxModel(torch.nn.Module):
    def __init__(self, num_node_features):
        super(GlobalToxModel, self).__init__()
        # Shared Encoder
        self.encoder = GCNConv(num_node_features, 128)
        
        # Task-Specific Heads
        self.head_tox21 = torch.nn.Linear(128, 12)
        self.head_clintox = torch.nn.Linear(128, 2)
        self.head_bbbp = torch.nn.Linear(128, 1)
        self.head_esol = torch.nn.Linear(128, 1)
        # Naya naam: 'lipo'
        self.head_lipo = torch.nn.Linear(128, 1) 

    def forward(self, x, edge_index, batch, task):
        x = self.encoder(x, edge_index).relu()
        x = global_mean_pool(x, batch)
        
        if task == 'tox21': return self.head_tox21(x)
        if task == 'clintox': return self.head_clintox(x)
        if task == 'bbbp': return self.head_bbbp(x)
        if task == 'esol': return self.head_esol(x)
        if task == 'lipo': return self.head_lipo(x) # Yahan bhi update kiya

# --- Training Pipeline ---
def train_model():
    # Tasks list mein 'lipo' update kiya
    tasks = ['tox21', 'clintox', 'bbbp', 'esol', 'lipo'] 
    model = GlobalToxModel(num_node_features=9) 
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    for task in tasks:
        print(f"--- Training on {task.upper()} ---")
        dataset = MoleculeNet(root='./data', name=task)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
        
        model.train()
        for epoch in range(1, 11): 
            total_loss = 0
            for data in loader:
                optimizer.zero_grad()
                out = model(data.x.float(), data.edge_index, data.batch, task=task)
                y = data.y.float()
                
                # Dynamic Loss update
                if task in ['esol', 'lipo']:
                    loss = F.mse_loss(out, y)
                else:
                    mask = ~torch.isnan(y)
                    loss = F.binary_cross_entropy_with_logits(out[mask], y[mask])
                
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Epoch {epoch} Loss: {total_loss/len(loader):.4f}")

    torch.save(model.state_dict(), 'multi_task_model.pth')
    print("Multi-task model saved as 'multi_task_model.pth'! 🚀")

if __name__ == "__main__":
    train_model()