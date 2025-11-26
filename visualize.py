import torch
import tonic
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# Setup the DVS Gesture dataset
# We group events into 3 time-bins to create "frames" we can actually see
sensor_size = tonic.datasets.DVSGesture.sensor_size
transform = tonic.transforms.Compose([
    tonic.transforms.ToFrame(sensor_size=sensor_size, n_time_bins=3)
])

# Load the test set
# I'm using shuffle=True to get a random gesture every time I run this
dataset = tonic.datasets.DVSGesture(save_to='./data', train=False, transform=transform)
loader = DataLoader(dataset, batch_size=1, shuffle=True)

print("Searching for a sample with clear movement...")

# Loop through the data to find a frame that isn't empty
# (Some frames in DVS datasets are just black silence)
final_events = None
for data, label in loader:
    events = data[0] # Grab the first item in the batch
    
    # Check if there are enough spikes (events) to make a good picture
    if events.sum() > 2000: 
        final_events = events
        break

if final_events is None:
    print("No good sample found. Try running the script again.")
    exit()

# Set up the plot with a dark background so the sparks stand out
plt.style.use('dark_background')
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

# Process each of the 3 time steps
for i in range(3):
    frame = final_events[i]
    
    # Create an empty RGB image (128x128)
    img = torch.zeros((128, 128, 3))
    
    # Map ON events to Green, OFF events to Red
    img[:,:,1] = frame[0] 
    img[:,:,0] = frame[1]
    
    # Normalize and Boost Contrast
    # Raw event counts are low, so we multiply by 4.0 to make them pop
    img = img / (img.max() + 1e-6)
    img = img * 4.0
    img = torch.clamp(img, 0, 1) # Clip values so they don't go over 1.0
    
    axes[i].imshow(img)
    axes[i].set_title(f"Time Step {i+1}")
    axes[i].axis('off')

plt.suptitle("Input Data: Asynchronous Event Stream", fontsize=14, color='white')
plt.savefig("dvs_sample.png", bbox_inches='tight', facecolor='black')
print("Done! Image saved as 'dvs_sample.png'")