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
                 in_channels, 
                 out_channels,
                 num_groupnorm_groups,
                 dropout_p,
                 num_resblocks=1,
                 add_upsample=True):
        super().__init__()
        # resenet
        self.resblocks = nn.ModuleList()
        for i in range(num_resblocks):
            conv_in_channels = in_channels if i == 0 else out_channels # input -> ouput, output -> output
            self.resblocks.append(
                ResidualLayer(
                    in_channels=conv_in_channels, 
                    out_channels=out_channels,
                    num_group_groupnorm=num_groupnorm_groups,
                    dropout_p=dropout_p,
                    time_embed_dim=None,
                    class_embed_dim=None
                )
            )
        
        self.upsampler = UpsampleLayer(in_channel=out_channels, with_conv=False) if add_upsample else nn.Identity()
        
    def forward(self, x: torch.Tensor):
        for block in self.resblocks:
            x = block(x)
        
        return self.upsampler(x)
            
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
                 in_channels,
                 out_channels,
                 groupnorm_groups,
                 dropout_p,
                 num_resblocks=2, 
                 factors=(128, 256, 512, 512), 
                 attn_num_blocks=2,
                 attn_num_heads=4,
                 attn_residual_connection=True
                 ):
        super().__init__()
        
        # Encoder Blocks
        self.encoder_blocks = nn.ModuleList()
        latent_channels = out_channels
        
        self.conv_in = nn.Conv2d(
            in_channels=in_channels, 
            out_channels=factors[0], 
            kernel_size=3, 
            padding=1,
            stride=1
        )
        
        
        for i in range(len(factors) - 1):
            
            self.encoder_blocks.append(
                VAEEncoderBlock(
                    in_channels=factors[i], 
                    out_channels=factors[i+1], 
                    num_res_blocks=num_resblocks,
                    groupnorm_groups=groupnorm_groups,
                    dropout_p=dropout_p,
                    add_downsample=True
                )
            )
        # Attention Block
        self.attnlayer = VAEAttentionResidualBlock(in_channels=factors[-1], 
                                                   dropout_p=dropout_p,
                                                   num_group_groupnorm=groupnorm_groups,
                                                   num_blocks=attn_num_blocks,
                                                   num_heads=attn_num_heads,
                                                   attention_residual_connection=attn_residual_connection)
        
        
        # Final Block
        self.norm_out = nn.GroupNorm(num_groups=groupnorm_groups, num_channels=factors[-1], eps=1e-6)
        self.final_layer = nn.Conv2d(in_channels=factors[-1], 
                                 out_channels=2*latent_channels, 
                                 kernel_size=3, 
                                 stride=1,
                                 padding='same')
        
    def forward(self, x):
        
        x = self.conv_in(x)
        for encoderblock in self.encoder_blocks:
            x = encoderblock(x)
            
        # x = self.encoder(x)
        x = self.attnlayer(x)
        x = self.norm_out(x)
        x = F.silu(x)
        return self.final_layer(x)

class VAEDecoder(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 groupnorm_num_groups,
                 dropout_p,
                 num_resblocks,
                 factors=(512, 512, 256, 128),
                 attn_num_blocks=2,
                 attn_num_heads=4,
                 attn_residual_connection=True
                 ):
        super().__init__()
        
        self.conv_in = nn.Conv2d(
            in_channels=in_channels, 
            out_channels=factors[0], 
            kernel_size=3, 
            stride=1, 
            padding=1
        )
        
        self.decoder_blocks = nn.ModuleList()
        
        for i in range(len(factors) - 1):
            self.decoder_blocks.append(
                VAEDecoderBlock(in_channels=factors[i], 
                                out_channels=factors[i+1], 
                                num_groupnorm_groups=groupnorm_num_groups, 
                                dropout_p=dropout_p, 
                                num_resblocks=num_resblocks, 
                                add_upsample=True)
                )
        
        last_channels = factors[-1]
        self.attn = VAEAttentionResidualBlock(in_channels=factors[0], 
                                              dropout_p=dropout_p, 
                                              num_blocks=attn_num_blocks, 
                                              num_heads=attn_num_heads, 
                                              attention_residual_connection=attn_residual_connection,
                                              num_group_groupnorm=groupnorm_num_groups)
        
        # Final Block
        self.norm_out = nn.GroupNorm(num_groups=groupnorm_num_groups, num_channels=last_channels, eps=1e-6)
        self.final_layer = nn.Conv2d(in_channels=last_channels, 
                                 out_channels=out_channels, 
                                 kernel_size=3, 
                                 stride=1,
                                 padding='same')
    
    def forward(self, x):
        x = self.conv_in(x)
        x = self.attn(x)
        
        for block in self.decoder_blocks:
            x = block(x)
            
        x = self.norm_out(x)
        x = F.silu(x)
        return self.final_layer(x)
            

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
    print("ResidualAttentionLayer: ", end="")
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
    print("Encoder: ", end='')
    x = torch.randn(1, 3, 512, 512)
    encoder = VAEEncoder(in_channels=3, 
                         out_channels=4, 
                         groupnorm_groups=32, 
                         dropout_p=0.0)
    print(encoder(x).shape)
    print('='*50) 
    
    x = torch.randn(1, 4, 64, 64)
    decoder = VAEDecoder(in_channels=4,
                         out_channels=3,
                         groupnorm_num_groups=4, 
                         dropout_p=0.1, 
                         num_resblocks=2, 
                         attn_num_blocks=2, 
                         attn_num_heads=4)
    
    print(decoder(x).shape, "Decoder shape final")
    
    