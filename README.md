# Auto Aim Training

PyTorch Lightning-based training pipeline for armor plate detection.

## Structure

- `unet_lightning.py` - UNet model as PyTorch Lightning module
- `ray_tune_runner.py` - Ray Tune hyperparameter optimization
- `train.ipynb` - Jupyter notebook for quick training
- `data/` - Data loading modules
- `configs/` - Configuration files

## Setup

```bash
# Using micromamba
micromamba env create -f environment.yml
micromamba activate auto_aim

# Or using pip
pip install -r requirements.txt
```

## Usage

### Quick Training
```python
# Run train.ipynb cells
```

### Hyperparameter Search
```python
python ray_tune_runner.py
```
