import torch
import torch.nn as nn

class BreastCancerNet(nn.Module):
    def __init__(self, input_size=30):
        super(BreastCancerNet, self).__init__()
        self.layer1 = nn.Linear(input_size, 16)
        self.layer2 = nn.Linear(16, 8)
        self.output = nn.Linear(8, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.sigmoid(self.output(x))
        return x

# Quick sanity check
if __name__ == "__main__":
    model = BreastCancerNet()
    print(model)
    dummy_input = torch.randn(5, 30)  # 5 samples, 30 features
    output = model(dummy_input)
    print("Output shape:", output.shape)
    print("Sample outputs:", output)