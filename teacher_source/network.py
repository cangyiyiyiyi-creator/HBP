import torch
from torch import nn
import torch.nn.functional as F

class InputUNet(nn.Module):
    """Small U-Net accepting one already-concatenated feature tensor."""
    def __init__(self, in_ch, out_ch=4, base=18, depth=3):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.GroupNorm(1,o),nn.GELU(),
                                 nn.Conv2d(o,o,3,padding=1),nn.GroupNorm(1,o),nn.GELU())
        self.enc=nn.ModuleList();channels=[];c=in_ch
        for d in range(depth):
            o=base*(2**d);self.enc.append(block(c,o));channels.append(o);c=o
        self.pool=nn.MaxPool2d(2);self.dec=nn.ModuleList()
        for d in reversed(range(depth)):
            o=base*(2**d);self.dec.append(block(c+channels[d],o));c=o
        self.out=nn.Conv2d(c,out_ch,1)

    def forward(self,x):
        skips=[]
        for encoder in self.enc:
            x=encoder(x);skips.append(x);x=self.pool(x)
        for index,decoder in enumerate(self.dec):
            skip=skips[-1-index];x=F.interpolate(x,size=skip.shape[-2:],mode="nearest")
            x=decoder(torch.cat((x,skip),1))
        return self.out(x)
