import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))
        
        nn.init.orthogonal_(self.weight)
        nn.init.zeros_(self.bias)
        nn.init.normal_(self.gate_scores, mean=-0.5, std=0.01)

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        return F.linear(x, self.weight * gates, self.bias)

class SparsityManager:
    def __init__(self, model):
        self.gate_params = [p for m in model.modules() if isinstance(m, PrunableLinear) for p in [m.gate_scores]]

    def get_sparsity_loss(self):
        return sum(torch.sigmoid(g).sum() for g in self.gate_params)

class PruningNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            PrunableLinear(3072, 512),
            nn.ReLU(),
            PrunableLinear(512, 256),
            nn.ReLU(),
            PrunableLinear(256, 10)
        )

    def forward(self, x):
        return self.net(x)

def train_model(model, loader, manager, optimizer, criterion, lmbda):
    model.train()
    total_loss = 0
    for images, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels) + lmbda * manager.get_sparsity_loss()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate_model(model, loader, manager):
    model.eval()
    correct = 0
    with torch.inference_mode():
        for images, labels in loader:
            preds = model(images).argmax(1)
            correct += (preds == labels).sum().item()

    accuracy = 100 * correct / len(loader.dataset)
    
    total_w, pruned_w = 0, 0
    all_gates = []
    for g in manager.gate_params:
        val = torch.sigmoid(g).detach()
        all_gates.append(val.view(-1))
        total_w += val.numel()
        pruned_w += (val < 0.01).sum().item()
        
    sparsity = 100 * pruned_w / total_w
    return accuracy, sparsity, torch.cat(all_gates).numpy()

def run_trial(l_val):
    t = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])
    
    train_load = DataLoader(datasets.CIFAR10('./data', train=True, download=True, transform=t), batch_size=64, shuffle=True)
    test_load = DataLoader(datasets.CIFAR10('./data', train=False, download=True, transform=t), batch_size=128)
    
    model = PruningNet()
    manager = SparsityManager(model)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()

    for epoch in range(10):
        loss = train_model(model, train_load, manager, opt, crit, l_val)
        print(f"L: {l_val} | Epoch: {epoch+1} | Loss: {loss:.4f}")
            
    return evaluate_model(model, test_load, manager)

if __name__ == "__main__":
    lambdas = [1e-4, 1e-3, 5e-3]
    results = []
    best_distribution = None
    
    for l in lambdas:
        acc, sp, gates = run_trial(l)
        results.append((l, acc, sp))
        if l == 5e-3:
            best_distribution = gates
            
    print(f"\n{'Lambda':<10} | {'Accuracy %':<12} | {'Sparsity %':<10}")
    for l, a, s in results:
        print(f"{l:<10} | {a:<12.2f} | {s:<10.2f}")
    
    plt.figure(figsize=(10, 6))
    plt.hist(best_distribution, bins=100, color='#2980b9', edgecolor='black', alpha=0.7)
    plt.title("Gate Distribution (Highest Sparsity Model)")
    plt.xlabel("Gate Value (Sigmoid Output)")
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.3)
    
    # Save plot to project folder
    plot_path = os.path.join(os.getcwd(), 'sparsity_distribution.png')
    plt.savefig(plot_path)
    print(f"\n[INFO] Plot saved successfully at: {plot_path}")
    plt.show()