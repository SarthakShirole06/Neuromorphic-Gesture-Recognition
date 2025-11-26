import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import snntorch as snn
from snntorch import functional as SF
from snntorch import surrogate
import tonic
import os

# Set device
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

class CSNN(nn.Module):
    """
    Convolutional Spiking Neural Network (CSNN) for Event-Based Gesture Recognition.
    
    Architecture:
        - 2x Conv2d layers with Batch Normalization and MaxPooling
        - Leaky Integrate-and-Fire (LIF) neurons
        - Surrogate Gradient Descent (Fast Sigmoid) for backpropagation
    """
    def __init__(self, num_classes=11, beta=0.5, slope=10):
        super().__init__()
        
        # Surrogate gradient required to overcome non-differentiable threshold function
        spike_grad = surrogate.fast_sigmoid(slope=slope)

        # Layer 1: Feature Extraction
        self.conv1 = nn.Conv2d(2, 16, 5, padding=2)
        self.pool1 = nn.MaxPool2d(4) # Spatial downsampling (128x128 -> 32x32)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        # Layer 2: Deep Feature Extraction
        self.conv2 = nn.Conv2d(16, 32, 5, padding=2)
        self.pool2 = nn.MaxPool2d(4) # Spatial downsampling (32x32 -> 8x8)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)

        # Layer 3: Classification
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(32 * 8 * 8, num_classes)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x):
        """
        Forward pass through the SNN.
        Args:
            x (Tensor): Input batch of shape [Batch, Time, Channels, Height, Width]
        Returns:
            spk_rec (Tensor): Output spikes of shape [Time, Batch, Num_Classes]
        """
        # Normalize input integration window to prevent membrane saturation
        # DVS events are aggregated into frames; scaling ensures V_mem stays within dynamic range.
        x = x.float() / 20.0 

        # Initialize membrane potentials
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        
        spk3_rec = []

        # Time-major format required for iterative processing
        x = x.permute(1, 0, 2, 3, 4)

        # Simulation loop over time steps
        for step in range(x.size(0)):
            # Block 1
            cur1 = self.pool1(self.conv1(x[step]))
            spk1, mem1 = self.lif1(cur1, mem1)

            # Block 2
            cur2 = self.pool2(self.conv2(spk1))
            spk2, mem2 = self.lif2(cur2, mem2)

            # Block 3
            cur3 = self.fc(self.flatten(spk2))
            spk3, mem3 = self.lif3(cur3, mem3)
            
            spk3_rec.append(spk3)

        return torch.stack(spk3_rec, dim=0)

def load_data(batch_size=8, time_bins=10):
    """
    Prepares the DVS128 Gesture dataset with temporal binning transformations.
    """
    sensor_size = tonic.datasets.DVSGesture.sensor_size
    
    # Transformation pipeline: DVS events -> Frame-based representation
    transform = tonic.transforms.Compose([
        tonic.transforms.ToFrame(sensor_size=sensor_size, n_time_bins=time_bins)
    ])

    trainset = tonic.datasets.DVSGesture(save_to='./data', train=True, transform=transform)
    loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, collate_fn=tonic.collation.PadTensors())
    
    return loader

def train():
    # Hyperparameters
    BATCH_SIZE = 8
    EPOCHS = 10
    LR = 0.002
    BETA = 0.5 # Fast decay for high temporal resolution

    # Initialization
    train_loader = load_data(batch_size=BATCH_SIZE)
    model = CSNN(beta=BETA).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = SF.ce_rate_loss() # Rate-coding loss function

    print(f"Initializing training on {device}...")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for batch_idx, (data, targets) in enumerate(train_loader):
            data, targets = data.to(device), targets.to(device)

            # Forward pass
            spk_rec = model(data)
            loss = loss_fn(spk_rec, targets)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Metrics
            total_loss += loss.item()
            vote = spk_rec.sum(dim=0)
            _, predicted = vote.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            if batch_idx % 20 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] Step [{batch_idx}] Loss: {loss.item():.4f}")

        acc = 100 * correct / total
        avg_loss = total_loss / len(train_loader)
        print(f"--> Epoch {epoch+1} Summary: Accuracy: {acc:.2f}% | Avg Loss: {avg_loss:.4f}")

    # Save model weights
    if not os.path.exists('./models'):
        os.makedirs('./models')
    torch.save(model.state_dict(), "./models/snn_gesture_final.pth")
    print("Training complete. Model saved.")

if __name__ == "__main__":
    train()