# Neuromorphic Gesture Recognition with Spiking Neural Networks

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch&logoColor=white)
![snnTorch](https://img.shields.io/badge/snnTorch-0.6+-purple)
![License](https://img.shields.io/badge/License-MIT-green)

## 📌 Project Overview
As an Electrical Engineering undergraduate, I became fascinated by the "energy bottleneck" in Edge AI. While modern Deep Learning achieves high accuracy, it requires massive computational power. This project explores **Neuromorphic Engineering**—specifically, using **Spiking Neural Networks (SNNs)** to process asynchronous event-based camera data with extreme energy efficiency.

Using the **IBM DVS128 Gesture Dataset**, I designed and trained a **Convolutional SNN** that mimics biological vision. Unlike standard CNNs that process redundant static frames, this model uses **Leaky Integrate-and-Fire (LIF)** neurons to process information only when movement occurs, resulting in >90% neural silence (sparsity).

### Visualizing the Input Data
The image below demonstrates the raw input fed into the SNN. Unlike standard cameras, the DVS sensor captures **asynchronous events**—changes in brightness—rather than static frames.

* **Green Pixels:** Represents an **ON-event** (increase in brightness).
* **Red Pixels:** Represents an **OFF-event** (decrease in brightness).
* **Black Space:** Represents silence (no movement), highlighting the inherent sparsity of the data.

![DVS Input Sample](dvs_sample.png)
*Figure 1: A visualization of a hand gesture (waving) integrated over three time steps. The sparse, edge-based nature of the data allows the SNN to process information efficiently, only expending energy where motion occurs.*

## 📊 Comparative Benchmarking
To validate the engineering value of this approach, I benchmarked the SNN against a traditional Frame-based CNN baseline.

| Metric | Standard CNN (Baseline) | **This Project (CSNN)** | Impact |
| :--- | :--- | :--- | :--- |
| **Input Type** | Static Frames (30 FPS) | **Asynchronous Events** | **Temporal Resolution** |
| **Operation** | Dense Matrix Mult. | **Sparse Accumulation** | **Compute Efficiency** |
| **Sparsity** | 0% (Always Active) | **92.36%** | **Massive Power Reduction** |
| **Est. Energy** | ~500 µJ / inference | **~0.0127 µJ / inference** | **>10,000x Improvement** |
| **Accuracy** | ~85% | **74.0%** | **Acceptable Trade-off** |

**Verdict:** While the SNN sacrifices some accuracy compared to a heavy CNN, the **orders-of-magnitude reduction in energy** makes it the superior choice for battery-powered IoT and wearable devices.

## 🧠 Methodology & Architecture

### The Challenge: Non-Differentiability
Spiking neurons have a discrete threshold function (fire/don't fire), which breaks standard Backpropagation. I implemented **Surrogate Gradient Descent** (Fast Sigmoid, slope=10) to approximate gradients during training, allowing the network to learn via BPTT (Backpropagation Through Time).

### Network Architecture
I designed a 3-layer Convolutional SNN optimized for spatial downsampling:
- **Input:** 128x128 DVS Event Stream (2 Polarity Channels)
- **Layer 1:** Conv2d (16 filters) $\rightarrow$ BatchNorm $\rightarrow$ **MaxPool (4x4)** $\rightarrow$ LIF Node
- **Layer 2:** Conv2d (32 filters) $\rightarrow$ BatchNorm $\rightarrow$ **MaxPool (4x4)** $\rightarrow$ LIF Node
- **Layer 3:** Flatten $\rightarrow$ Linear $\rightarrow$ LIF Output (11 Classes)

### 🔧 Critical Design Decisions (Learning Curve)
During the research process, I encountered the "Dead Neuron" problem where the network failed to learn (stuck at 9% random guessing). I engineered three specific solutions to resolve this:
1.  **Input Normalization:** The raw DVS event counts were saturating the membrane potentials. I implemented a scaling factor (`x / 20.0`) to normalize input voltage.
2.  **Fast Membrane Decay ($\beta=0.5$):** I observed that the default decay ($\beta=0.9$) was too slow for fast hand gestures. Lowering $\beta$ allowed neurons to reset quickly, capturing high-frequency motion.
3.  **Aggressive Pooling:** To mitigate the curse of dimensionality on a small dataset, I used aggressive 4x4 MaxPooling to reduce the feature space before the dense layer.

## 📂 Project Structure
```text
Neuromorphic-Gesture-Recognition/
├── data/                  # Dataset storage (Ignored by Git)
├── models/                # Saved model weights (.pth)
├── train.py               # Main training pipeline & Architecture definition
├── evaluate.py            # Inference script for Energy/Sparsity analysis
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
````

## 🚀 Getting Started

### 1\. Prerequisites

Ensure you have Python 3.10 or 3.11 installed. Clone the repository and install dependencies:

```bash
git clone [https://github.com/SarthakShirole06/Neuromorphic-Gesture-Recognition.git](https://github.com/SarthakShirole06/Neuromorphic-Gesture-Recognition.git)
cd Neuromorphic-Gesture-Recognition
pip install -r requirements.txt
```

### 2\. Run Energy Analysis

To reproduce the research metrics (Sparsity & Energy) using the pre-trained model:

```bash
python evaluate.py
```

*Note: The dataset (\~1GB) will automatically download to the `./data` folder on the first run.*

### 3\. Train from Scratch

To retrain the CSNN model:

```bash
python train.py
```

## 🔮 Future Scope

This project serves as a proof-of-concept for software-based SNNs. The next phase of research focuses on **Hardware Deployment**:

  * **FPGA Acceleration:** Porting the inference logic to Xilinx FPGAs using VHDL/Verilog to validate real-time latency (\<1ms).
  * **Neuromorphic Chips:** Deploying the model on **Intel Loihi 2** or **SynSense Speck** hardware to measure *actual* (not estimated) power consumption.
  * **Live Integration:** Interfacing with a physical **iniVation DVXplorer** camera for real-time gesture control of robotic manipulators.

## 📚 References

  * **Dataset:** Amir, A., et al. "A Low Power, Fully Event-Based Gesture Recognition System." CVPR (2017).
  * **Framework:** Eshraghian, J. K., et al. "Training Spiking Neural Networks Using Lessons From Deep Learning." Proceedings of the IEEE (2023).

-----

*This project was conducted as an independent research initiative to explore hardware-aware AI algorithms.*