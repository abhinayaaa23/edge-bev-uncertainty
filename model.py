import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

class UNetMCDropout(nn.Module):
    def __init__(self, encoder_name="resnet18", num_classes=5, dropout_p=0.2):
        super().__init__()
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
        )

        # Add Dropout2d to decoder blocks for MC Dropout later
        for block in self.unet.decoder.blocks:
            block.conv2 = nn.Sequential(
                block.conv2,
                nn.Dropout2d(p=dropout_p)
            )

    def forward(self, x):
        # Pad height 336 -> 352 so UNet can downsample by 32 cleanly, then crop back
        x_padded = F.pad(x, (0, 0, 8, 8), mode="reflect")
        logits_padded = self.unet(x_padded)
        return logits_padded[:, :, 8:-8, :]

    def enable_mc_dropout(self):
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout2d):
                m.train()
