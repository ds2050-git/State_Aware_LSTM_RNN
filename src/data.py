import glob
import os
import re
from collections import Counter
import torch
import config as C

PAT=re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[.,!?;:]")
UNK="<unk>"
EOS="<eos>"
PUNCT=set(".,!?;:")


def tokenize(text):
    return PAT.findall(text.lower())


def _resolve_split_files(split):
    base_dir=getattr(C,"LOCAL_DATA_DIR","data/wikitext")
    candidates=["validation","valid"] if split=="validation" else [split]
    extensions=["parquet","txt","tokens","csv","jsonl"]

    for name in candidates:
        for ext in extensions:
            matches=sorted(glob.glob(os.path.join(base_dir,f"*{name}*.{ext}")))
            if matches:
                return ext,matches

    raise FileNotFoundError(
        f"No local file found for split '{split}' in '{base_dir}' "
        f"(looked for {candidates} with extensions {extensions})."
    )


def read_split(split,limit=None):
    from datasets import load_dataset

    ext,files=_resolve_split_files(split)
    loader_type="json" if ext=="jsonl" else ("text" if ext=="tokens" else ext)
    ds=load_dataset(loader_type,data_files={split:files},split=split)

    text_col="text" if "text" in ds.column_names else ds.column_names[0]
    toks=[]
    for row in ds:
        val=row[text_col]
        if not val:
            continue
        t=tokenize(str(val))
        if not t:
            continue
        toks.extend(t)
        toks.append(EOS)
        if limit and len(toks)>=limit:
            break
    return toks


def build_vocab(tokens):
    cnt=Counter(tokens)
    cnt.pop(EOS,None)
    return [UNK,EOS]+[w for w,_ in cnt.most_common(C.VOCAB_SIZE-2)]


def encode(tokens,stoi):
    return torch.tensor([stoi.get(t,0) for t in tokens],dtype=torch.long)


def prepare(force=False):
    path=os.path.join(C.DATA_DIR,"cache.pt")
    if os.path.exists(path) and not force:
        return torch.load(path)
    os.makedirs(C.DATA_DIR,exist_ok=True)
    train=read_split("train",C.TRAIN_TOKENS)
    itos=build_vocab(train)
    stoi={w:i for i,w in enumerate(itos)}
    data=dict(
        train=encode(train,stoi),
        valid=encode(read_split("validation"),stoi),
        test=encode(read_split("test"),stoi),
        itos=itos,
    )
    torch.save(data,path)
    return data