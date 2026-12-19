"""Makes Aura/Aura/VocalModel from anvuew's karaoke BS-RoFormer (GPL-3.0).

    curl -LO https://huggingface.co/anvuew/karaoke_bs_roformer/resolve/main/karaoke_bs_roformer_anvuew.ckpt
    uv run --python 3.12 --with "torch==2.7.*" --with "coremltools>=9" --with "numpy<2.4" \
        scripts/vocal-model/convert.py karaoke_bs_roformer_anvuew.ckpt Aura/Aura/VocalModel

SHA-256 of the checkpoint: 206d04757cb5f75ca3b55f8a0a48f5c26aa2351d4ff3c7adbfc9affa30ea3ae4

The network is the published one, laid out for the Neural Engine: every tensor is
(1, channels, bands, frames), every linear a 1x1 convolution, and the spectrum is real and
imaginary planes rather than complex numbers. It is cut into four parts of three layers each,
which compile reliably on an Apple TV where the whole did not, with weights in 8 bits.
Needs about 3 GB of memory per part, so the parts are made one at a time.

Interface: spectrum (1, 4, 1025, 384), planes L re, L im, R re, R im of a 2048-point Hann STFT
with hop 512 at 44.1 kHz -> mask for the lead vocals, same shape, to multiply in as complex numbers.
"""
import subprocess, sys
from itertools import groupby

import coremltools as ct
import coremltools.optimize.coreml as cto
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

FRAMES, PARTS = 384, 4
BANDS=[2]*24+[4]*12+[12]*8+[24]*8+[48]*8+[128,129]; NB=len(BANDS)
class Norm(nn.Module):
    def __init__(s,d): super().__init__(); s.gamma=nn.Parameter(torch.ones(d)); s.d=d
    def forward(s,x):
        x=x/(x.abs().amax(1,keepdim=True)+1e-4)
        return x*torch.rsqrt(x.square().mean(1,keepdim=True)+1e-5)*s.gamma.view(1,-1,1,1)
class Attn(nn.Module):
    def __init__(s,d,n,time):
        super().__init__(); s.norm=Norm(d); s.q=nn.Conv2d(d,512,1,bias=False); s.k=nn.Conv2d(d,512,1,bias=False); s.v=nn.Conv2d(d,512,1,bias=False)
        s.gates=nn.Conv2d(d,8,1); s.out=nn.Conv2d(512,d,1,bias=False); s.time=time; s.n=n
        s.setfreqs(1/(10000**(torch.arange(0,64,2).float()/64)))
    def setfreqs(s,f):
        a=torch.arange(s.n).float()[:,None]*f[None]; s.register_buffer('cos',a.cos()[None,None],persistent=False); s.register_buffer('sin',a.sin()[None,None],persistent=False)
    def heads(s,x,B,T):
        x=x.reshape(8,64,B,T); return x.permute(0,2,3,1) if s.time else x.permute(0,3,2,1)   # 8, batch, seq, 64
    def rot(s,x):  # weights are loaded with the rotary pairs split into halves
        a,b=x[...,:32],x[...,32:]; return torch.cat([a*s.cos-b*s.sin,b*s.cos+a*s.sin],-1)
    def forward(s,x):
        _,_,B,T=x.shape; x=s.norm(x)
        q=s.rot(s.heads(s.q(x),B,T)); k=s.rot(s.heads(s.k(x),B,T)); v=s.heads(s.v(x),B,T)
        o=torch.matmul(torch.softmax(torch.matmul(q*0.125,k.transpose(-1,-2)),-1),v)
        o=o.permute(0,3,1,2) if s.time else o.permute(0,3,2,1)
        g=torch.sigmoid(s.gates(x)).reshape(8,1,B,T)
        return s.out((o*g).reshape(1,512,B,T))
class FF(nn.Module):
    def __init__(s,d): super().__init__(); s.norm=Norm(d); s.a=nn.Conv2d(d,4*d,1); s.b=nn.Conv2d(4*d,d,1)
    def forward(s,x): return s.b(F.gelu(s.a(s.norm(x))))
class Block(nn.Module):
    def __init__(s,d,n,time): super().__init__(); s.at=Attn(d,n,time); s.ff=FF(d); 
    def forward(s,x): x=x+s.at(x); return x+s.ff(x)
class Core(nn.Module):
    """A run of layers, each along time then along bands."""
    def __init__(s,T,depth,d=256): super().__init__(); s.l=nn.ModuleList([m for _ in range(depth) for m in (Block(d,T,True),Block(d,NB,False))])
    def forward(s,x):
        for b in s.l: x=b(x)
        return x

GROUPS=[(w,len(list(g))) for w,g in groupby(BANDS)]     # (bins, how many bands)
class Full(nn.Module):
    """spectrum (1, 4, 1025, T), planes L re, L im, R re, R im -> vocal mask, same layout."""
    def __init__(s,T,depth=12,d=256):
        super().__init__(); s.core=Core(T,depth,d); s.final=Norm(d); s.T=T
        P=lambda *a: nn.Parameter(torch.zeros(*a))
        s.g=nn.ParameterList([P(n,4*w,1) for w,n in GROUPS]); s.w=nn.ParameterList([P(n,d,4*w) for w,n in GROUPS]); s.b=nn.ParameterList([P(n,d,1) for w,n in GROUPS])
        s.h=P(NB,4*d,d); s.hb=P(NB,4*d,1); s.o=nn.ParameterList([P(n,8*w,4*d) for w,n in GROUPS]); s.ob=nn.ParameterList([P(n,8*w,1) for w,n in GROUPS])
    def embed(s,x):
        T=s.T; at=0; f=[]
        for i,(w,n) in enumerate(GROUPS):
            y=x[:,:,at:at+w*n].reshape(4,n,w,T).permute(1,2,0,3).reshape(n,4*w,T); at+=w*n   # band, (f, s, c)
            y=y/(y.abs().amax(1,keepdim=True)+1e-4); y=y*torch.rsqrt(y.square().mean(1,keepdim=True)+1e-5)*s.g[i]
            f.append(torch.matmul(s.w[i],y)+s.b[i])
        return torch.cat(f,0).permute(1,0,2).unsqueeze(0)
    def mask(s,x):
        T=s.T; x=s.final(x)[0].permute(1,0,2)                 # band, d, T
        h=torch.tanh(torch.matmul(s.h,x)+s.hb); at=0; r=[]
        for i,(w,n) in enumerate(GROUPS):
            y=torch.matmul(s.o[i],h[at:at+n])+s.ob[i]; at+=n
            y=y[:,:4*w]*torch.sigmoid(y[:,4*w:])
            r.append(y.reshape(n,w,4,T).permute(2,0,1,3).reshape(1,4,n*w,T))
        return torch.cat(r,2)
    def forward(s,x): return s.mask(s.core(s.embed(x)))
def load(path,T):
    sd=torch.load(path,map_location='cpu',weights_only=True); m=Full(T); used=set()
    def g(k): used.add(k); return sd[k]
    cv=lambda c,k,b=True:(c.weight.copy_(g(k+'.weight')[:,:,None,None]), b and c.bias.copy_(g(k+'.bias')))
    perm=torch.cat([torch.arange(32)*2,torch.arange(32)*2+1]); P=torch.cat([perm+64*h for h in range(8)])
    with torch.no_grad():
        for i,b in enumerate(m.core.l):
            k=f'layers.{i//2}.{i%2}.layers.0.'; a=b.at
            q,kk,v=g(k+'0.to_qkv.weight').chunk(3,0)
            a.q.weight.copy_(q[P][:,:,None,None]); a.k.weight.copy_(kk[P][:,:,None,None]); a.v.weight.copy_(v[:,:,None,None])
            a.setfreqs(g(k+'0.rotary_embed.freqs')); a.norm.gamma.copy_(g(k+'0.norm.gamma')); cv(a.gates,k+'0.to_gates'); cv(a.out,k+'0.to_out.0',False)
            b.ff.norm.gamma.copy_(g(k+'1.net.0.gamma')); cv(b.ff.a,k+'1.net.1'); cv(b.ff.b,k+'1.net.4')
        m.final.gamma.copy_(g('final_norm.gamma')); n0=0
        for i,(w,n) in enumerate(GROUPS):
            for j in range(n):
                k=f'band_split.to_features.{n0+j}.'; m.g[i][j,:,0]=g(k+'0.gamma'); m.w[i][j]=g(k+'1.weight'); m.b[i][j,:,0]=g(k+'1.bias')
                k=f'mask_estimators.0.to_freqs.{n0+j}.0.'; m.h[n0+j]=g(k+'0.weight'); m.hb[n0+j,:,0]=g(k+'0.bias'); m.o[i][j]=g(k+'2.weight'); m.ob[i][j,:,0]=g(k+'2.bias')
            n0+=n
    assert used==set(sd), set(sd)-used
    return m.eval()

class Part(nn.Module):
    def __init__(s,full,i):
        super().__init__(); n=len(full.core.l)//PARTS; s.i=i; s.full=full; s.l=full.core.l[i*n:(i+1)*n]
    def forward(s,x):
        if s.i==0: x=s.full.embed(x)
        for b in s.l: x=b(x)
        return s.full.mask(x) if s.i==PARTS-1 else x

def convert(checkpoint,folder,i):
    first,last=i==0,i==PARTS-1
    part=Part(load(checkpoint,FRAMES),i).eval(); x=torch.randn(1,4,1025,FRAMES) if first else torch.randn(1,256,NB,FRAMES)
    with torch.no_grad(): traced=torch.jit.trace(part,x,check_trace=False)
    model=ct.convert(traced,inputs=[ct.TensorType(name='spectrum' if first else 'x',shape=x.shape,dtype=np.float16)],
                     outputs=[ct.TensorType(name='mask' if last else 'y',dtype=np.float16)],
                     minimum_deployment_target=ct.target.iOS18,compute_precision=ct.precision.FLOAT16,skip_model_load=True)
    config=cto.OptimizationConfig(global_config=cto.OpLinearQuantizerConfig(mode='linear_symmetric',weight_threshold=2048))
    cto.linear_quantize_weights(model,config).save(f'{folder}/VocalSplit{i+1}.mlpackage')

if __name__=='__main__':
    if len(sys.argv)==4: convert(sys.argv[1],sys.argv[2],int(sys.argv[3]))
    else:
        for i in range(PARTS): subprocess.run([sys.executable,__file__,*sys.argv[1:3],str(i)],check=True)
