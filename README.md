# Fine-grained Analysis on the Generalization of Multimodal Metric Learning

This project provides a modular framework for validating theoretical generalization bounds in multimodal metric learning. It supports synthetic data generation (Complementary vs. Redundant) and interfaces for real-world datasets.

## Installation

```bash
pip install -r requirements.txt
```



## Configuration

Edit hyperparameters in `src/config.py`.

## Usage

Run the full experimental suite:

bash

`python main.py`



## Features

- **Modular Data**: Supports synthetic generation and real data wrappers.
- **Advanced Models**: Configurable Siamese networks via `src/models/networks.py`.
- **Logging**: Automatic logging to Weights & Biases (`wandb`) and local `.txt` files in `results/`.
- **Logic**: Includes training with Early Stopping, Test Loss calculation, and Risk Reduction metrics.