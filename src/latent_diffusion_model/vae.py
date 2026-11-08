from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import AutoencoderKLConfig

from .lpips import LPIPS
from .patchgan import NLDiscriminator
from .modules import AttentionLayer, ResidualLayer
from .modules import UpsampleLayer
from .modules import DownsampleLayer


class VAEEncoderBlock(nn.Module):
    def __init__(self, 
                 in_channels, 
                 out_channels, 
                 num_res_blocks,
                 groupnorm_groups=32,
                 dropout_p=0.0,
                 add_downsample=True):
        super().__init__()
        
        # Resnet blocks
        self.resblocks = nn.ModuleList()
        for i in range(num_res_blocks):
            conv_in_channels = in_channels if i == 0 else out_channels
            self.resblocks.append(
                ResidualLayer(
                    in_channels=conv_in_channels,
                    out_channels=out_channels,
                    num_group_groupnorm=groupnorm_groups,
                    dropout_p=dropout_p,
                    time_embed_dim=None,
                    class_embed_dim=None
                )
            )
            
        # Down Block
        self.downsample = DownsampleLayer(in_channels=out_channels) if add_downsample else nn.Identity()
    
    def forward(self, x):
        for module in self.resblocks:
            x = module(x)
        
        return self.downsample(x)

class VAEDecoderBlock(nn.Module):
    def __init__(self, 
                 in_channel, 
                 out_channels,
                 num_groupnorm_groups,
                 dropout_p,
                 num_resblocks=1,
                 add_upsample=True):
        super().__init__()
        self.upsampler = UpsampleLayer(in_channel=in_channel, with_conv=False) if add_upsample else nn.Identity()
        
        # resenet
        self.resblocks = nn.ModuleList()
        for _ in range(num_resblocks):
            self.resblocks.append(
                ResidualLayer(
                    in_channels=in_channel, 
                    out_channels=out_channels,
                    num_group_groupnorm=num_groupnorm_groups,
                    dropout_p=dropout_p,
                    time_embed_dim=None,
                    class_embed_dim=None
                )
            )
        
    def forward(self, x: torch.Tensor):
        x = self.upsampler(x)
        
        for block in self.resblocks:
            x = block(x)
        
        return x
            
class VAEAttentionResidualBlock(nn.Module):
    def __init__(self, 
                 in_channels,
                 dropout_p,
                 num_group_groupnorm=4,
                 num_blocks=2,
                 num_heads=4,
                 attention_residual_connection=True
                 ) -> None:
        super().__init__()
        self.resnetblocks = nn.ModuleList()
        self.attnblocks = nn.ModuleList()
        
        # Always one ResNet block at the front
        self.resnetblocks.append(
            ResidualLayer(
                in_channels=in_channels,
                out_channels=in_channels,
                num_group_groupnorm=num_group_groupnorm,
                dropout_p=dropout_p,
                time_embed_dim=None,
                class_embed_dim=None
            )
        )
        
        for _ in range(num_blocks):
            self.attnblocks.append(
                AttentionLayer(embedding_dim=in_channels, 
                               num_heads=num_heads,
                               num_groups_groupnorm=num_group_groupnorm,
                               residual_connection=attention_residual_connection,
                               dropout=dropout_p,
                               return_dim='2D',
                               )
            )
            
            self.resnetblocks.append(
                ResidualLayer(in_channels=in_channels,
                              out_channels=in_channels,
                              num_group_groupnorm=num_group_groupnorm,
                              dropout_p=dropout_p,
                              time_embed_dim=None,
                              class_embed_dim=None
                              )
            )
        
    def forward(self, x: torch.Tensor):
        x = self.resnetblocks[0](x)
        
        for  resnetblock, attnblock in zip(self.resnetblocks[1:], self.attnblocks):
            x = attnblock(x)
            x = resnetblock(x)
        
        return x
        
        
        
    
class VAEEncoder(nn.Module):
    def __init__(self,
                 groupnorm_groups,
                 dropout_p,
                 num_resblocks=2, 
                 factors=[64, 128, 256, 256, 512], 
                 latent_channels=4,
                 attn_num_blocks=2,
                 attn_num_heads=4,
                 attn_residual_connection=True
                 ):
        super().__init__()
        
        # Encoder Blocks
        self.encoder_blocks = nn.ModuleList()
        in_channels = factors[0]
        
        for i in range(len(factors) - 1):
            out_channels = factors[i+1]
            
            self.encoder_blocks.append(
                VAEEncoderBlock(
                    in_channels=in_channels, 
                    out_channels=out_channels, 
                    num_res_blocks=num_resblocks,
                    groupnorm_groups=groupnorm_groups,
                    dropout_p=dropout_p,
                    add_downsample=True
                )
            )
            in_channels = out_channels
        
        # self.encoder = nn.Sequential(
        #     *encoder_blocks
        # )
        
        # Attention Block
        self.attnlayer = VAEAttentionResidualBlock(in_channels=in_channels, 
                                                   dropout_p=dropout_p,
                                                   num_group_groupnorm=groupnorm_groups,
                                                   num_blocks=attn_num_blocks,
                                                   num_heads=attn_num_heads,
                                                   attention_residual_connection=attn_residual_connection)
        
        
        # Final Block
        self.final_layer = nn.Conv2d(in_channels=in_channels, 
                                 out_channels=2*latent_channels, 
                                 kernel_size=3, 
                                 stride=1,
                                 padding='same')
        
    def forward(self, x):
        for encoderblock in self.encoder_blocks:
            x = encoderblock(x)
            
        # x = self.encoder(x)
        x = self.attnlayer(x)
        return self.final_layer(x)

class VAEDecoder(nn.Module):
    def __init__(self, factor):
        super().__init__()
        pass
    
    def forward(self, x):
        pass

class DiagonalGuassianDistribution(nn.Module):
    pass


class AutoencoderKL(nn.Module):
    def __init__(self, config: AutoencoderKLConfig):
        super().__init__()
        factor = config.factor
        self.encoder = Encoder(factor)
        self.decoder = Decoder(factor)
        self.bottleneck = DiagonalGuassianDistribution()
        
        self.mse_loss = nn.MSELoss()
        self.lpips_loss = LPIPS()
        self.patchgan_loss = NLDiscriminator(img_channels=config.img_channel, start_dim=config.patchgan_start_dim)
        
    def encode(self, x):
        return x
    
    def decode(self, x):
        return x
    
    def forward(self, x: torch.Tensor):
        batch_size = x.shape[0]
        original_x = x
        x = self.encode(x)
        x, kl_loss = self.bottleneck(x)
        generated_x = self.decode(x)
        
        # # Reconstructoin Loss
        # rec_loss = self.mse_loss(generated_x, original_x)    
        
        # # LpipsLoss
        # lpips_loss = self.lpips_loss(generated_x, original_x)
                
        # # PatchGan Loss
        # patch_gan_loss = self.patchgan_loss(generated_x).mean() # using mean for avg of patches
         

        
        
        
        
        # total_loss = rec_loss + self.config.lpips_weight * lpips_loss + patchgan_loss
        
        return generated_x
        
    

if __name__ == "__main__":
    x = torch.randn(1, 32, 32, 32)
    print('='*50)
    print("ResidualAttentionLayer")
    print('='*50)
    time_embedding = torch.randn(1, 100)
    model = VAEAttentionResidualBlock(
        in_channels=32,
        num_blocks=2,
        num_heads=4,
        attention_residual_connection=True,
        num_group_groupnorm=4,
        dropout_p=0.0
    )
    print(model(x).shape)
    
    print('='*50)
    print("Encoder Block")
    model = VAEEncoderBlock(in_channels=32, 
                            out_channels=32, 
                            num_res_blocks=2, 
                            groupnorm_groups=4, 
                            dropout_p=0.0, 
                            add_downsample=True)
    print(model(x).shape)
    print('='*50) 
    
    print('='*50)
    print("Encoder")
    x = torch.randn(1, 64, 512, 512)
    model = VAEEncoder(groupnorm_groups=32, dropout_p=0.0)
    print(model(x).shape)
    print('='*50) 
    
    