import argparse
import json
import os
import random
import time
import torch
import config as C
from src.data import prepare
from src.models import build,count_params
from src.trainer import batchify,evaluate,fit

def latency(model,device,n=50):
    x=torch.randint(2,1000,(1,C.CONTEXT),device=device)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        if device.type=="cuda":
            torch.cuda.synchronize()
        t0=time.perf_counter()
        for _ in range(n):
            model(x)
        if device.type=="cuda":
            torch.cuda.synchronize()
    return (time.perf_counter()-t0)/n*1000

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",default="both",choices=["base","modified","both"])
    ap.add_argument("--epochs",type=int,default=C.EPOCHS)
    a=ap.parse_args()
    C.EPOCHS=a.epochs
    random.seed(C.SEED)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp=C.AMP and device.type=="cuda"
    data=prepare()
    vocab=len(data["itos"])
    print(f"vocab {vocab} | train tokens {len(data['train']):,} | device {device}")
    test=batchify(data["test"],C.EVAL_BATCH,device)
    path=os.path.join(C.MODEL_DIR,"results.json")
    results=json.load(open(path)) if os.path.exists(path) else {}
    for name in (["base","modified"] if a.model=="both" else [a.model]):
        torch.manual_seed(C.SEED)
        model=build(name,vocab,C.EMBED_DIM,C.HIDDEN_DIM,C.NUM_LAYERS,C.DROPOUT)
        t0=time.time()
        best=fit(name,model,data,device)
        minutes=(time.time()-t0)/60
        model.load_state_dict(torch.load(os.path.join(C.MODEL_DIR,f"{name}.pt"),map_location=device)["state"])
        res=evaluate(model,test,device,amp)
        print(f"{name} TEST ppl {res['ppl']:.2f} | top1 {res['top1']*100:.2f}% | top5 {res['top5']*100:.2f}%")
        results[name]=dict(params=count_params(model),test=res,best_val=best,train_minutes=minutes,latency_ms=latency(model,device),epochs=C.EPOCHS)
        with open(path,"w") as f:
            json.dump(results,f,indent=2)
        del model
        if device.type=="cuda":
            torch.cuda.empty_cache()

if __name__=="__main__":
    main()
