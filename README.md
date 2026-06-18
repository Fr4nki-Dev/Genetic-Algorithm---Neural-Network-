# Neural Network Optimisation and Planning Logic

This repository contains selected artificial intelligence work covering neural network architecture search, convolutional neural network classification, and symbolic planning logic.

## Overview

The project is split into three main parts:

1. **Genetic Algorithm for Neural Architecture Search**  
   Uses a genetic algorithm to search for neural network architectures for speech/vowel classification.

2. **Best Network Evaluation**  
   Loads the selected neural network architecture and evaluates it against a validation split.

3. **Fashion-MNIST CNN Classifier**  
   Implements and trains a convolutional neural network for image classification using PyTorch and torchvision.

4. **Planning Logic Report**  
   Explains action preconditions, effects, first-order logic, CNF conversion, and linear temporal logic for a simple robotic planning scenario.

## Repository Structure

```text
neural_network_optimisation_and_planning/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   ├── neural_architecture_search.py
│   ├── evaluate_best_network.py
│   └── fashion_mnist_cnn.py
│
└── report/
    └── project_report.md
```

## Technologies Used

- Python
- NumPy
- SciPy
- scikit-learn
- librosa
- PyTorch
- torchvision
- Matplotlib

## How to Run

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Scripts

### Genetic Algorithm Architecture Search

This script expects the PCVC `.mat` dataset files to be available inside a folder named `ECS759P_CW2/` in the repository root.

```bash
python notebooks/neural_architecture_search.py
```

The script trains multiple candidate neural network architectures and saves the best model weights as `best_net.pth`.

### Best Network Evaluation

Run this after generating `best_net.pth`:

```bash
python notebooks/evaluate_best_network.py
```

### Fashion-MNIST CNN

```bash
python notebooks/fashion_mnist_cnn.py
```

The CNN script downloads Fashion-MNIST automatically through torchvision. It is written to use CUDA, so a compatible GPU environment is recommended.

## Key Skills Demonstrated

- Genetic algorithms for neural architecture search
- State encoding, selection, crossover, and mutation
- Neural network training and evaluation with PyTorch
- Multi-class classification using cross-entropy loss
- CNN design for image classification
- Training/validation accuracy and loss analysis
- Symbolic planning with first-order logic and temporal logic

## Notes

Large datasets, generated model weights, cached files, and training outputs are excluded from version control using `.gitignore`.
