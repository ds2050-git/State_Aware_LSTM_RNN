import torch
import torch.nn as nn

class LockedDropout(nn.Module):
    def __init__(self,p):
        super().__init__()
        self.p=p
    def forward(self,x):
        if not self.training or self.p==0:
            return x
        mask=x.new_empty(x.size(0),1,x.size(2)).bernoulli_(1-self.p)/(1-self.p)
        return x*mask

class Backbone(nn.Module):
    def __init__(self,vocab,embed,hidden,layers,dropout):
        super().__init__()
        self.hidden=hidden
        self.layers=layers
        self.embed=nn.Embedding(vocab,embed)
        self.drop=LockedDropout(dropout)
        self.proj=nn.Linear(hidden,embed)
        self.out=nn.Linear(embed,vocab)
        self.out.weight=self.embed.weight
        nn.init.uniform_(self.embed.weight,-0.1,0.1)
        nn.init.zeros_(self.out.bias)
    def init_hidden(self,batch,device):
        z=torch.zeros(self.layers,batch,self.hidden,device=device)
        return z,z.clone()
    def head(self,x):
        return self.out(self.proj(self.drop(x)))

class BaseLSTM(Backbone):
    def __init__(self,vocab,embed,hidden,layers,dropout):
        super().__init__(vocab,embed,hidden,layers,dropout)
        self.rnn=nn.LSTM(embed,hidden,layers,batch_first=True,dropout=dropout)
        for n,p in self.rnn.named_parameters():
            if "bias_ih" in n:
                p.data[hidden:2*hidden]=1.0
    def forward(self,x,hidden=None):
        if hidden is None:
            hidden=self.init_hidden(x.size(0),x.device)
        y,hidden=self.rnn(self.drop(self.embed(x)),hidden)
        return self.head(y),hidden

class WMCLayer(nn.Module):
    def __init__(self,inp,hidden):
        super().__init__()
        self.hidden=hidden
        self.wx=nn.Linear(inp,4*hidden)
        self.wh=nn.Linear(hidden,4*hidden,bias=False)
        self.wc=nn.Linear(hidden,2*hidden,bias=False)
        self.wo=nn.Linear(hidden,hidden,bias=False)
        self.norm=nn.LayerNorm(hidden)
        with torch.no_grad():
            self.wx.bias[hidden:2*hidden]=1.0
    def forward(self,x,state):
        h,c=state
        H=self.hidden
        gx=self.wx(x)
        outs=[]
        for t in range(x.size(1)):
            g=(gx[:,t]+self.wh(h)).float()
            w=torch.tanh(self.wc(c)).float()
            i=torch.sigmoid(g[:,:H]+w[:,:H])
            f=torch.sigmoid(g[:,H:2*H]+w[:,H:])
            z=torch.tanh(g[:,2*H:3*H])
            c=f*c+i*z
            o=torch.sigmoid(g[:,3*H:]+torch.tanh(self.wo(c)).float())
            h=o*torch.tanh(self.norm(c))
            outs.append(h)
        return torch.stack(outs,1),(h,c)

class ModifiedLSTM(Backbone):
    def __init__(self,vocab,embed,hidden,layers,dropout):
        super().__init__(vocab,embed,hidden,layers,dropout)
        self.cells=nn.ModuleList([WMCLayer(embed if k==0 else hidden,hidden) for k in range(layers)])
    def forward(self,x,hidden=None):
        if hidden is None:
            hidden=self.init_hidden(x.size(0),x.device)
        h0,c0=hidden
        x=self.drop(self.embed(x))
        hs=[]
        cs=[]
        for k,cell in enumerate(self.cells):
            y,(h,c)=cell(x,(h0[k],c0[k]))
            if k>0:
                y=y+x
            hs.append(h)
            cs.append(c)
            x=self.drop(y)
        return self.head(x),(torch.stack(hs),torch.stack(cs))

REGISTRY={"base":BaseLSTM,"modified":ModifiedLSTM}

def build(name,vocab,embed,hidden,layers,dropout):
    return REGISTRY[name](vocab,embed,hidden,layers,dropout)

def count_params(model):
    return sum(p.numel() for p in model.parameters())
