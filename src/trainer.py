import json
import math
import os
import random
import time
import torch
import torch.nn.functional as F
from tqdm import tqdm
import config as C

def batchify(ids,batch,device):
    n=ids.size(0)//batch
    return ids[:n*batch].view(batch,n).to(device)

def detach(h):
    return tuple(t.detach() for t in h)

def lr_factor(step,total):
    if step<C.WARMUP:
        return (step+1)/C.WARMUP
    p=min(1.0,(step-C.WARMUP)/max(1,total-C.WARMUP))
    return 0.02+0.98*0.5*(1+math.cos(math.pi*p))

@torch.no_grad()
def evaluate(model,data,device,amp):
    model.eval()
    h=model.init_hidden(data.size(0),device)
    tl=0.0
    n=0
    c1=0
    c5=0
    na=0
    for i in range(0,data.size(1)-1,C.BPTT):
        l=min(C.BPTT,data.size(1)-1-i)
        x=data[:,i:i+l]
        y=data[:,i+1:i+1+l]
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
            out,h=model(x,h)
        out=out.float()
        tl+=F.cross_entropy(out.reshape(-1,out.size(-1)),y.reshape(-1),reduction="sum").item()
        n+=y.numel()
        m=y!=0
        hit=out.topk(5,-1).indices==y.unsqueeze(-1)
        c1+=(hit[...,0]&m).sum().item()
        c5+=(hit.any(-1)&m).sum().item()
        na+=m.sum().item()
    return dict(loss=tl/n,ppl=math.exp(tl/n),top1=c1/na,top5=c5/na)

def fit(name,model,data,device):
    amp=C.AMP and device.type=="cuda"
    train=batchify(data["train"],C.BATCH_SIZE,device)
    valid=batchify(data["valid"],C.EVAL_BATCH,device)
    model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=C.LR,weight_decay=C.WEIGHT_DECAY)
    total=math.ceil((train.size(1)-1)/C.BPTT)*C.EPOCHS
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:lr_factor(s,total))
    scaler=torch.amp.GradScaler(device.type,enabled=amp)
    hist=dict(train_loss=[],val_loss=[],val_ppl=[],val_top1=[],val_top5=[],epoch_sec=[])
    best=float("inf")
    os.makedirs(C.MODEL_DIR,exist_ok=True)
    cfg=dict(embed=C.EMBED_DIM,hidden=C.HIDDEN_DIM,layers=C.NUM_LAYERS,dropout=C.DROPOUT)
    for ep in range(C.EPOCHS):
        model.train()
        t0=time.time()
        hidden=model.init_hidden(C.BATCH_SIZE,device)
        run=0.0
        steps=0
        bar=tqdm(range(random.randint(0,C.BPTT-1),train.size(1)-1,C.BPTT),desc=f"{name} {ep+1}/{C.EPOCHS}")
        for i in bar:
            l=min(C.BPTT,train.size(1)-1-i)
            x=train[:,i:i+l]
            y=train[:,i+1:i+1+l]
            hidden=detach(hidden)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
                out,hidden=model(x,hidden)
            loss=F.cross_entropy(out.float().reshape(-1,out.size(-1)),y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),C.CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run+=loss.item()
            steps+=1
            if steps%50==0:
                bar.set_postfix(loss=f"{run/steps:.3f}")
        m=evaluate(model,valid,device,amp)
        hist["train_loss"].append(run/steps)
        hist["val_loss"].append(m["loss"])
        hist["val_ppl"].append(m["ppl"])
        hist["val_top1"].append(m["top1"])
        hist["val_top5"].append(m["top5"])
        hist["epoch_sec"].append(time.time()-t0)
        print(f"{name} epoch {ep+1}: train {run/steps:.3f} | val ppl {m['ppl']:.2f} | top1 {m['top1']*100:.2f}% | top5 {m['top5']*100:.2f}%")
        if m["loss"]<best:
            best=m["loss"]
            torch.save(dict(state=model.state_dict(),name=name,itos=data["itos"],cfg=cfg),os.path.join(C.MODEL_DIR,f"{name}.pt"))
        with open(os.path.join(C.MODEL_DIR,f"{name}_history.json"),"w") as f:
            json.dump(hist,f)
    return best
