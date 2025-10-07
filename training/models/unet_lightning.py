import torch
import torch.nn as nn
import pytorch_lightning as pl
from typing import Dict, Any, Tuple

from utils.metrics import dice_coefficient, iou_score


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers.extend([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ])
        self.double_conv = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class UNetLightning(pl.LightningModule):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 32,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        scheduler_patience: int = 10,
        scheduler_factor: float = 0.5,
    ):
        super().__init__()
        self.save_hyperparameters()
        
        # UNet architecture
        self.enc1 = DoubleConv(in_channels, base_channels, dropout=0.1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc2 = DoubleConv(base_channels, base_channels * 2, dropout=0.1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc3 = DoubleConv(base_channels * 2, base_channels * 4, dropout=0.2)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.bottleneck = DoubleConv(base_channels * 4, base_channels * 8, dropout=0.2)
        
        self.upconv3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base_channels * 8, base_channels * 4, dropout=0.2)
        
        self.upconv2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base_channels * 4, base_channels * 2, dropout=0.1)
        
        self.upconv1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base_channels * 2, base_channels, dropout=0.1)
        
        self.out = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        
        self.criterion = nn.BCEWithLogitsLoss()
        self.example_input_array = torch.randn(1, in_channels, 640, 640)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        enc3 = self.enc3(self.pool2(enc2))
        
        bottleneck = self.bottleneck(self.pool3(enc3))
        
        dec3 = self.upconv3(bottleneck)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)
        
        return self.out(dec1)
    
    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        images, masks = batch
        outputs = self(images)
        loss = self.criterion(outputs, masks)
        dice = dice_coefficient(outputs, masks)
        iou = iou_score(outputs, masks)
        
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train_dice', dice, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train_iou', iou, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)
        
        return loss
    
    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        images, masks = batch
        outputs = self(images)
        loss = self.criterion(outputs, masks)
        dice = dice_coefficient(outputs, masks)
        iou = iou_score(outputs, masks)
        
        self.log('val_loss', loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_dice', dice, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_iou', iou, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)
        
        return {'val_loss': loss, 'val_dice': dice, 'val_iou': iou}
    
    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        images, masks = batch
        outputs = self(images)
        loss = self.criterion(outputs, masks)
        dice = dice_coefficient(outputs, masks)
        iou = iou_score(outputs, masks)
        
        self.log('test_loss', loss, on_step=False, on_epoch=True, sync_dist=True)
        self.log('test_dice', dice, on_step=False, on_epoch=True, sync_dist=True)
        self.log('test_iou', iou, on_step=False, on_epoch=True, sync_dist=True)
        
        return {'test_loss': loss, 'test_dice': dice, 'test_iou': iou}
    
    def predict_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        images, _ = batch
        logits = self(images)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        return preds
    
    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=self.hparams.scheduler_factor,
            patience=self.hparams.scheduler_patience,
            min_lr=1e-7,
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val_dice',
                'interval': 'epoch',
                'frequency': 1,
                'strict': True,
            }
        }
    
    def on_train_epoch_end(self) -> None:
        current_lr = self.optimizers().param_groups[0]['lr']
        self.log('learning_rate', current_lr, on_epoch=True, prog_bar=False)
