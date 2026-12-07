import re
import time
import torch
import torch.nn.functional as F
import config as C
from src.data import tokenize,PUNCT
from src.models import build

def detok(words):
    return re.sub(r" ([.,!?;:])",r"\1"," ".join(words))

class Predictor:
    def __init__(self,ckpt,device):
        cfg=ckpt["cfg"]
        self.device=device
        self.itos=ckpt["itos"]
        self.stoi={w:i for i,w in enumerate(self.itos)}
        self.model=build(ckpt["name"],len(self.itos),cfg["embed"],cfg["hidden"],cfg["layers"],cfg["dropout"])
        self.model.load_state_dict(ckpt["state"])
        self.model.to(device).eval()
        self.punct=[i for w,i in self.stoi.items() if w in PUNCT]
    def ids(self,text):
        return [self.stoi.get(w,0) for w in tokenize(text)[-C.CONTEXT:]]
    @torch.no_grad()
    def logits(self,ids):
        out,_=self.model(torch.tensor([ids],device=self.device))
        return out[0,-1].float()
    def top(self,text,k=5,temperature=1.0,punct=False):
        ids=self.ids(text)
        if not ids:
            return [],0.0
        t0=time.perf_counter()
        lg=self.logits(ids)/temperature
        if self.device.type=="cuda":
            torch.cuda.synchronize()
        ms=(time.perf_counter()-t0)*1000
        lg[[0,1]]=float("-inf")
        if not punct:
            lg[self.punct]=float("-inf")
        v,i=F.softmax(lg,-1).topk(k)
        return [(self.itos[j],q) for j,q in zip(i.tolist(),v.tolist())],ms
    def generate(self,text,n=16,temperature=0.8,k=40):
        ids=self.ids(text)
        words=[]
        for _ in range(n):
            lg=self.logits(ids[-C.CONTEXT:])/temperature
            lg[[0,1]]=float("-inf")
            v,i=lg.topk(k)
            j=i[torch.multinomial(F.softmax(v,-1),1)].item()
            ids.append(j)
            words.append(self.itos[j])
        return detok(words)

def load_predictor(name,device):
    import os
    p=os.path.join(C.MODEL_DIR,f"{name}.pt")
    if not os.path.exists(p):
        return None
    return Predictor(torch.load(p,map_location=device),device)
