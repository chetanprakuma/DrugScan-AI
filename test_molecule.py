import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import from_smiles
import warnings

warnings.filterwarnings("ignore")

class DrugScanGNN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(DrugScanGNN, self).__init__()
        self.conv1 = GCNConv(num_node_features, 64)
        self.conv2 = GCNConv(64, 64)
        self.out = torch.nn.Linear(64, num_classes)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = global_mean_pool(x, batch)
        x = self.out(x)
        return x

def test_real_drug(smiles_string, drug_name):
    print(f"\n🧪 Scanning: {drug_name}")
    graph_data = from_smiles(smiles_string)
    
    model = DrugScanGNN(num_node_features=9, num_classes=12)
    model.load_state_dict(torch.load('drugscan_tox21_model.pth', weights_only=True))
    model.eval()

    batch = torch.zeros(graph_data.num_nodes, dtype=torch.long)
    with torch.no_grad():
        output = model(graph_data.x.float(), graph_data.edge_index, batch)
        probs = torch.sigmoid(output)[0]
        
        # New Logic: Count how many of the 12 toxic assays are triggered
        failed_tests = (probs > 0.5).sum().item()
        max_risk = probs.max().item() * 100
        
        print(f"--- AI Toxicology Report ---")
        print(f"🔬 Bio-Assays Failed: {failed_tests} / 12")
        
        if failed_tests >= 3:
            print(f"🛑 HIGH ALERT: Multiple toxicity hits! (Max Risk: {max_risk:.2f}%)")
        elif failed_tests >= 1:
            print(f"🟠 WARNING: Potential toxicity in specific assays. (Max Risk: {max_risk:.2f}%)")
        else:
            print(f"✅ SAFE: Cleared all toxicity tests. (Max Risk: {max_risk:.2f}%)")
    print("-" * 40)

if __name__ == "__main__":
    while True:
        user_smiles = input("👉 Enter SMILES (or 'exit'): ")
        if user_smiles.lower() in ['exit', 'quit']: break
        test_real_drug(user_smiles, "Molecule")