"""Shared two-layer causal Transformer and fixed Tiny Shakespeare corpus."""
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
CFG = dict(dim=128, layers=2, heads=4, context=64, auxiliary_lr=.001)


class Attention(nn.Module):
    def __init__(self,d,h):
        super().__init__();self.h=h;self.qkv=nn.Linear(d,3*d,bias=False);self.proj=nn.Linear(d,d,bias=False)
        self.logit_observer = None
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(x).reshape(b,t,3,self.h,d//self.h).permute(2,0,3,1,4).unbind(0)
        if self.logit_observer is not None and self.training:
            self.logit_observer(self, q, k)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        return self.proj(y.transpose(1,2).reshape(b,t,d))


class Block(nn.Module):
    def __init__(self,d,h):
        super().__init__();self.ln1=nn.LayerNorm(d);self.attn=Attention(d,h)
        self.ln2=nn.LayerNorm(d);self.mlp=nn.Sequential(nn.Linear(d,4*d,bias=False),nn.GELU(),nn.Linear(4*d,d,bias=False))
    def forward(self,x):
        x=x+self.attn(self.ln1(x));return x+self.mlp(self.ln2(x))


class LanguageModel(nn.Module):
    def __init__(self,vocab):
        super().__init__();d=CFG['dim'];self.embed=nn.Embedding(vocab,d)
        self.pos=nn.Embedding(CFG['context'],d)
        self.blocks=nn.ModuleList([Block(d,CFG['heads']) for _ in range(CFG['layers'])])
        self.norm=nn.LayerNorm(d);self.head=nn.Linear(d,vocab,bias=False)
        self.apply(self.init)
    def init(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)):nn.init.normal_(m.weight,std=.02)
    def forward(self,x,y=None):
        z=self.embed(x)+self.pos(torch.arange(x.shape[1],device=x.device))
        for block in self.blocks:z=block(z)
        logits=self.head(self.norm(z))
        loss=None if y is None else F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1))
        return logits,loss


def data():
    raw=(ROOT/'data/tinyshakespeare.txt').read_bytes();text=raw.decode('utf-8');cut=int(.9*len(text))
    vocab=sorted(set(text[:cut]));stoi={c:i for i,c in enumerate(vocab)}
    assert set(text[cut:])<=set(vocab)
    seq=torch.tensor([stoi[c] for c in text],dtype=torch.long)
    return seq[:cut],seq[cut:],dict(vocab=vocab,train_chars=cut,val_chars=len(text)-cut,
                                  sha256=hashlib.sha256(raw).hexdigest())
