import torch
import torch.nn as nn
import torch.nn.functional as F

from src.gating import GLU, ContextGating

class Model(nn.Module):
    def __init__(
        self,
        n_input_ch, # int
        activation, # str
        conv_dropout, # int
        kernel_size, # list
        padding, # list
        stride, # list
        nb_filters, # list
        pooling, # list
        normalization, # str
        res_layers, # list
        input_size, # tuple
        bn_eps, # int
        bn_momentum, # int
        **kwargs
        ):
        
        # Local variable
        super(Model, self).__init__()
        
        self.n_input_ch = n_input_ch
        self.activation = activation
        self.conv_dropout = conv_dropout
        self.kernel_size = kernel_size
        self.padding = padding
        self.stride = stride
        self.nb_filters = nb_filters
        self.pooling = pooling
        self.normalization = normalization
        self.res_layers = res_layers
        self.input_size = input_size
        self.bn_eps = bn_eps
        self.bn_momentum = bn_momentum 

        self.conv = nn.ModuleList()
        self.norm = nn.ModuleList()
        self.act = nn.ModuleList()
        self.drop = nn.ModuleList()
        self.pool = nn.ModuleList()
        self.skip = nn.ModuleList()
        self.norm_skip = nn.ModuleList()

        # Conv_block
        def make_conv(i):
            n_in = n_input_ch if i == 0 else nb_filters[i - 1]
            n_out = nb_filters[i]
            
            return nn.Conv2d(
                n_in,
                n_out,
                kernel_size[i],
                stride[i],
                padding[i]
                )

        # Nomarlization
        def make_norm(i):
            n_out = nb_filters[i]

            if normalization == "batch":
                return nn.BatchNorm2d(n_out, eps = bn_eps, momentum = bn_momentum)
            elif normalization == "layer":
                return nn.GroupNorm(1, n_out)
            else:
                return nn.Identity()

        # Activation
        def make_act(i):
            n_out = nb_filters[i]
            act = activation

            if act == "leakyrelu":
                return nn.LeakyReLU(0.2)
            elif act == "relu":
                return nn.ReLU()
            elif act == "glu":
                return GLU(n_out)
            elif act == "cg":
                return ContextGating(n_out)
            else:
                return nn.Identity()

        # DropOut
        def make_drop(i):
            if (i == 1) and (conv_dropout > 0):
                return nn.Dropout2d(conv_dropout)
            else:
                return nn.Identity()

        # Residual
        def make_skip(i):
            n_in = n_input_ch if i == 0 else nb_filters[i - 1]
            n_out = nb_filters[i]

            if res_layers[i] == 0: # None_ResNet
                return None
            
            elif res_layers[i] ==  1: # Use_ResNet 
                if n_in == n_out:
                    return nn.Identity()

                else: 
                    return nn.Conv2d(
                            n_in,
                            n_out,
                            kernel_size=1,
                            bias=False
                            )

        def make_decoder_conv(i):
            n_in = nb_filters[i + 1] + nb_filters[i]
            n_out = nb_filters[i]

            return nn.Conv2d(
                n_in,
                n_out,
                kernel_size=3,
                padding=1
            )

        # Decoder_Module
        self.decoder_conv = nn.ModuleList()
        self.decoder_norm = nn.ModuleList()
        self.decoder_act = nn.ModuleList()

        # Encoder_Setup
        for i in range(len(self.nb_filters)):
            self.conv.append(make_conv(i))
            self.norm.append(make_norm(i))
            self.act.append(make_act(i))
            self.drop.append(make_drop(i))
            self.pool.append(nn.AvgPool2d(pooling[i]))

            self.skip.append(make_skip(i))
            self.norm_skip.append(make_norm(i))


        # Decoder_Setup
        for i in reversed(range(len(self.nb_filters) - 1)):
            self.decoder_conv.append(
                nn.Conv2d(
                    nb_filters[i + 1] + nb_filters[i],
                    nb_filters[i],
                    kernel_size=kernel_size[i],
                    stride=1,
                    padding=padding[i]
                )
            )

            self.decoder_norm.append(make_norm(i))
            self.decoder_act.append(make_act(i))


        # Output
        self.output = nn.Conv2d(
            nb_filters[0],
            n_input_ch,
            kernel_size=1
        )

        
    def forward(self, x):

        skip_features = []

        # Encoder
        for i in range(len(self.nb_filters)):

            branch = x

            x = self.conv[i](x)
            x = self.norm[i](x)
            x = self.act[i](x)

            if self.res_layers[i] == 1:
                skip = self.skip[i](branch)

                if not isinstance(self.skip[i], nn.Identity):
                    skip = self.norm_skip[i](skip)

                x = x + skip

            x = self.drop[i](x)

            if i < len(self.nb_filters) - 1:
                skip_features.append(x)
                x = self.pool[i](x)

        # Decoder
        for i in range(len(self.decoder_conv)):

            skip = skip_features[-(i + 1)]

            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

            x = torch.cat([x, skip], dim=1)

            x = self.decoder_conv[i](x)
            x = self.decoder_norm[i](x)
            x = self.decoder_act[i](x)


        # Output
        x = self.output(x)

        return x
