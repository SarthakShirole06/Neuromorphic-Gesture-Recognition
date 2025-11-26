import torch
from torch.utils.data import DataLoader
import tonic
from train import CSNN  # Import the class from your main file

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def calculate_sparsity_and_energy(model_path):
    """
    Loads the trained SNN and benchmarks sparsity and dynamic energy consumption.
    """
    # Load Dataset (Test Split)
    sensor_size = tonic.datasets.DVSGesture.sensor_size
    transform = tonic.transforms.Compose([
        tonic.transforms.ToFrame(sensor_size=sensor_size, n_time_bins=10)
    ])
    testset = tonic.datasets.DVSGesture(save_to='./data', train=False, transform=transform)
    test_loader = DataLoader(testset, batch_size=8, shuffle=False, collate_fn=tonic.collation.PadTensors())

    # Load Model
    model = CSNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    total_spikes = 0
    total_neurons = 0
    batches_processed = 0
    
    # Energy Constant (based on Intel Loihi 45nm process benchmarks)
    JOULES_PER_SPIKE = 0.9e-12 

    print("Starting evaluation...")
    with torch.no_grad():
        for data, _ in test_loader:
            data = data.to(device)
            
            # Hook the forward pass to get spikes (simplified for this script)
            # Note: For strict analysis, hooks should be used on layer outputs.
            # Here we infer from the model structure known in train.py
            
            # Manual forward pass to capture intermediate spikes
            x = data.float() / 20.0 
            x = x.permute(1, 0, 2, 3, 4)
            
            mem1, mem2, mem3 = model.lif1.init_leaky(), model.lif2.init_leaky(), model.lif3.init_leaky()
            
            for step in range(x.size(0)):
                cur1 = model.pool1(model.conv1(x[step]))
                spk1, mem1 = model.lif1(cur1, mem1)
                
                cur2 = model.pool2(model.conv2(spk1))
                spk2, mem2 = model.lif2(cur2, mem2)
                
                cur3 = model.fc(model.flatten(spk2))
                spk3, mem3 = model.lif3(cur3, mem3)

                # Accumulate metrics
                total_spikes += spk1.sum() + spk2.sum() + spk3.sum()
                total_neurons += spk1.numel() + spk2.numel() + spk3.numel()
            
            batches_processed += 1
            if batches_processed >= 20: break # Benchmark on subset

    sparsity = 1.0 - (total_spikes / total_neurons)
    energy_uJ = (total_spikes / (batches_processed * 8)) * JOULES_PER_SPIKE * 1e6

    print("-" * 30)
    print(f"Avg Sparsity: {sparsity*100:.2f}%")
    print(f"Dynamic Energy: {energy_uJ:.4f} µJ/inf")
    print("-" * 30)

if __name__ == "__main__":
    calculate_sparsity_and_energy("./models/snn_gesture_final.pth")