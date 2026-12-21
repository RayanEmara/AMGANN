"""A mesh-conditioned convolutional multiscale map from compatible loads to pressure."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def metric_channels(mesh, cells, a):
    """Inverse logical metric, local volume, and inverse Schur diagonal."""
    x,y = (v.reshape(cells+1,cells+1) for v in mesh.p)
    ax,bx = np.gradient(x,1/cells)
    ay,by = np.gradient(y,1/cells)
    det = ax*by-bx*ay
    # Schur annihilates constants. A00 on the full mesh equals 1^T A_pinned 1.
    diag = np.r_[a.sum(),a.diagonal()].reshape(x.shape)
    chans = np.stack([np.ones_like(x),(bx*bx+by*by)/det-1,
                      (ax*ax+ay*ay)/det-1,-(ax*bx+ay*by)/det,np.log(det),1/diag])
    if not np.isfinite(chans).all() or (det<=0).any():
        raise ValueError('Invalid mesh metric')
    return torch.from_numpy(chans[None].astype('float32'))


class MultiscalePressure(nn.Module):
    """Shared encoder/decoder, summed compatible restrictions, and global coarse context.

    The linear control uses these same trainable convolutions and metric gates.
    Per-input scalar normalization cancels exactly in its linear operations.
    No biases are used, so the response to a zero residual is identically zero.
    """
    def __init__(self, nonlinear):
        super().__init__()
        self.nonlinear = nonlinear
        width=8
        self.encoder=nn.Conv2d(6,width,3,padding=1,padding_mode='replicate',bias=False)
        self.mix=nn.Conv2d(width,width,3,padding=1,padding_mode='replicate',bias=False)
        self.decoder=nn.Conv2d(width+1,width,3,padding=1,padding_mode='replicate',bias=False)
        self.out=nn.Conv2d(width,1,1,bias=False)
        nn.init.normal_(self.out.weight,std=.018)

    def activate(self,x):
        return torch.tanh(x) if self.nonlinear else x

    def forward(self,load,metrics):
        scale=load.square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1e-25)
        r=load/scale
        features=[]
        while True:
            context=self.activate(self.encoder(r*metrics))
            context=context+self.activate(self.mix(context))
            features.append(context)
            if min(r.shape[-2:]) <= 4:
                break
            # Zero padding plus summation conserves the sum of the compatible
            # load even on odd-sized pressure grids.
            pad=(0,r.shape[-1]%2,0,r.shape[-2]%2)
            r=4*F.avg_pool2d(F.pad(r,pad),2)
            metrics=F.avg_pool2d(F.pad(metrics,pad,mode='replicate'),2)
        pred=torch.zeros_like(r)
        for ctx in reversed(features):
            if pred.shape[-2:] != ctx.shape[-2:]:
                pred=F.interpolate(pred,size=ctx.shape[-2:],mode='bilinear',align_corners=True)
            pred=pred+self.out(self.activate(self.decoder(torch.cat((ctx,pred),dim=1))))
        return (pred-pred[...,:1,:1])*scale


def lift(r,cells):
    full=np.r_[-r.sum(),r].reshape(1,1,cells+1,cells+1)
    return torch.from_numpy(full.astype('float32'))


def tensor_matrix(a):
    coo=a.tocoo()
    return torch.sparse_coo_tensor(np.stack([coo.row,coo.col]),coo.data.astype('float32'),coo.shape).coalesce()


def train(groups,path,nonlinear,steps):
    rng=np.random.default_rng(457)
    torch.manual_seed(457)
    net=MultiscalePressure(nonlinear)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=1e-5)
    for it in range(steps):
        ds=groups[rng.integers(len(groups))]
        idx=rng.choice(len(ds['loads']),6,replace=True)
        loads,targets=ds['loads'][idx],ds['targets'][idx]
        p=net(loads,ds['metrics']).flatten(1)[:,1:]
        rp=torch.sparse.mm(ds['matrix'],p.T).T
        rhs=loads.flatten(1)[:,1:]
        # A small field term rewards recovery of smooth low-frequency pressure
        # missed by residual-only fitting. Each trajectory scale contributes.
        relr=(rp-rhs).square().mean(1) / rhs.square().mean(1).clamp_min(1e-9)
        err=p-targets
        relp=err.square().mean(1)/targets.square().mean(1).clamp_min(1e-8)
        loss=(torch.log1p(relr)+.15*torch.log1p(relp)).mean()
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if it == 3*steps//4:
            for param in opt.param_groups:
                param['lr']*=.25
    torch.save(net.state_dict(),path)


class Inference:
    def __init__(self,mode,path,metrics):
        self.model=MultiscalePressure(mode=='unet')
        self.model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.model.eval()
        self.metrics=metrics
        self.cells=metrics.shape[-1]-1

    def __call__(self,residual):
        # Normalize in float64 before casting tiny late-time residuals.
        norm=max(float(np.sqrt(residual@residual/len(residual))),1e-30)
        with torch.inference_mode():
            pred=self.model(lift(residual/norm,self.cells),self.metrics)
        return pred.numpy().ravel()[1:].astype(float)*norm
