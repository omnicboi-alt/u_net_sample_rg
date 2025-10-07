import ray
from ray import tune
from ray.tune.integration.pytorch_lightning import TuneReportCallback
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping

# Import your Lightning module here
# from unet_lightning import UNetLightning
# from data.armor_datamodule import ArmorDataModule


def train_model(config_dict, checkpoint_dir=None):
    """Ray Tune training function."""
    
    # User-defined parameters - modify as needed
    # model = YourLightningModule(**config_dict)
    # datamodule = YourDataModule()
    
    # Callbacks
    tune_callback = TuneReportCallback(metrics={"val_dice": "val_dice"})
    early_stop = EarlyStopping(monitor="val_dice", patience=10, mode="max")
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=50,  # User-defined
        accelerator="auto",
        devices="auto",
        callbacks=[tune_callback, early_stop],
        enable_progress_bar=False,
    )
    
    # trainer.fit(model, datamodule=datamodule)


def run_experiments():
    """Run Ray Tune experiments with user-defined parameters."""
    
    # User-defined search space
    search_space = {
        # "learning_rate": tune.loguniform(1e-5, 1e-3),
        # "base_channels": tune.choice([16, 32, 64]),
        # "weight_decay": tune.loguniform(1e-6, 1e-4),
    }
    
    analysis = tune.run(
        train_model,
        config=search_space,
        num_samples=10,  # User-defined
        resources_per_trial={"cpu": 2, "gpu": 1},  # User-defined
        local_dir="./ray_results",
        name="experiment_name",  # User-defined
    )
    
    print("Best config:", analysis.best_config)
    print("Best score:", analysis.best_result["val_dice"])
    
    ray.shutdown()


if __name__ == "__main__":
    ray.init()
    run_experiments()
