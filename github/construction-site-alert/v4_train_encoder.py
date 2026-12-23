"""Export a portable DINOv2-S encoder; timm is only required for this conversion."""
from hashlib import sha256
from pathlib import Path
import torch
import timm
from v4_model import ROOT

WEIGHTS=ROOT/'weights/v4_dino.pth'
TARGET=ROOT/'weights/v4_dino_encoder.pt'
DIGEST='120606d7ac0927e8fe3661d1f0f6705f80e5202203547e79d7d88d9bfa80e648'

def main():
    if sha256(WEIGHTS.read_bytes()).hexdigest()!=DIGEST:
        raise RuntimeError('Incomplete or incorrect DINOv2 weights')
    net=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=False,num_classes=0)
    net.load_state_dict(torch.load(WEIGHTS,map_location='cpu',weights_only=True))
    net.set_input_size(img_size=224)
    net.eval()
    torch.set_num_threads(2)
    with torch.inference_mode():
        x=torch.randn(1,3,224,224)
        traced=torch.jit.trace(net,x,check_trace=False).eval()
        x2=torch.randn(2,3,224,224)
        assert torch.allclose(net(x2),traced(x2),rtol=1e-3,atol=1e-4)
        with TARGET.open('wb') as f:torch.jit.save(traced,f)
    print('DINOv2 export checked on two batch sizes.',flush=True)

if __name__=='__main__':main()
