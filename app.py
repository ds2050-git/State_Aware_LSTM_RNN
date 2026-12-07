import html
from pathlib import Path

import streamlit as st
import torch

import config as C
from src.arch_diagram import render_architectures
from src.predictor import detok, load_predictor

st.set_page_config(
    page_title="LSTM: Base vs Modified",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE, MOD, PEEK, RES="#6EE7F9", "#FFB020", "#C084FC", "#34D399"


@st.cache_resource(show_spinner="Loading pretrained models…")
def load_pair():
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return load_predictor("base", device), load_predictor("modified", device)


@torch.no_grad()
def greedy(pred, text, n=8, punct=False):
    ids=pred.ids(text)
    if not ids:
        return ""
    words=[]
    for _ in range(n):
        lg=pred.logits(ids[-C.CONTEXT:]).clone()
        lg[[0, 1]]=float("-inf")
        if not punct:
            lg[pred.punct]=float("-inf")
        j=int(lg.argmax())
        ids.append(j)
        words.append(pred.itos[j])
    return detok(words)


st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700;9..144,900&family=Instrument+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

    #MainMenu, footer, header {{visibility:hidden}}
    .stApp {{
        background:
            radial-gradient(900px 500px at 12% -5%, rgba(110,231,249,.10), transparent 60%),
            radial-gradient(900px 500px at 92% 0%, rgba(255,176,32,.10), transparent 60%),
            #08090D;
        color:#C9CDDA;
        font-family:'Instrument Sans',sans-serif;
    }}
    .block-container {{padding-top:2.2rem;padding-bottom:4rem;max-width:1240px}}

    .hero {{padding:1.4rem 0 .6rem}}
    .eyebrow {{font:600 .78rem 'JetBrains Mono',monospace;letter-spacing:.14em;color:{MOD};text-transform:uppercase}}
    .hero h1 {{font:900 clamp(2.2rem,5vw,3.8rem)/1.05 'Fraunces',serif;color:#F4F5F9;margin:.5rem 0 1rem;padding:0}}
    .hero h1 span.b {{color:{BASE}}} .hero h1 span.m {{color:{MOD}}}
    .lead {{color:#A5ABBC;max-width:780px;line-height:1.65;font-size:1.05rem}}

    .sec {{display:flex;align-items:baseline;gap:14px;margin:3rem 0 1rem;
           border-bottom:1px solid rgba(255,255,255,.08);padding-bottom:.6rem}}
    .sec .num {{font:600 .82rem 'JetBrains Mono',monospace;color:{MOD};letter-spacing:.08em}}
    .sec .ttl {{font:700 1.7rem 'Fraunces',serif;color:#F4F5F9}}

    .cards {{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px;margin:.4rem 0 .6rem}}
    .card {{background:linear-gradient(160deg,rgba(255,255,255,.06),rgba(255,255,255,.02));
            border:1px solid rgba(255,255,255,.09);border-radius:16px;padding:1.1rem 1.2rem}}
    .card .k {{font:600 .7rem 'JetBrains Mono',monospace;letter-spacing:.1em;text-transform:uppercase}}
    .card h4 {{font:700 1.15rem 'Fraunces',serif;color:#F4F5F9;margin:.45rem 0 .4rem}}
    .card p {{font-size:.92rem;line-height:1.55;color:#A5ABBC;margin:0}}

    .eqhead {{display:flex;align-items:center;gap:10px;font:700 1.25rem 'Fraunces',serif;color:#F4F5F9;margin-bottom:.3rem}}
    .eqhead i {{display:inline-block;width:10px;height:10px;border-radius:50%}}
    .eqhead small {{margin-left:auto;font:600 .72rem 'JetBrains Mono',monospace;color:#6B7183}}
    .eqbox {{background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.08);border-radius:16px;padding:.8rem 1rem}}
    .stMarkdown .katex {{color:#E4E7F0;font-size:1.05em}}

    .pill {{display:inline-block;font:600 .72rem 'JetBrains Mono',monospace;padding:.28rem .7rem;border-radius:99px;
            border:1px solid rgba(255,255,255,.14);color:#C9CDDA;margin:0 .4rem .4rem 0}}

    .pbar {{display:flex;align-items:center;gap:10px;margin:.38rem 0;font:600 .85rem 'JetBrains Mono',monospace}}
    .pbar .w {{width:96px;color:#F4F5F9;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
    .pbar .t {{flex:1;height:12px;background:rgba(255,255,255,.06);border-radius:99px;overflow:hidden}}
    .pbar .t b {{display:block;height:100%;border-radius:99px}}
    .pbar .v {{width:52px;text-align:right;color:#A5ABBC}}
    .gen {{margin-top:.8rem;padding:.7rem .9rem;border-radius:12px;background:rgba(255,255,255,.04);
           border:1px solid rgba(255,255,255,.08);font-size:.95rem;color:#C9CDDA;line-height:1.5}}

    .foot {{margin-top:3rem;color:#6B7183;font:.75rem 'JetBrains Mono',monospace;text-align:center}}
    </style>
    """,
    unsafe_allow_html=True,
)


def sec(num: str, title: str) -> None:
    st.markdown(
        f'<div class="sec"><span class="num">{num}</span><span class="ttl">{title}</span></div>',
        unsafe_allow_html=True,
    )


def card(kind: str, color: str, title: str, body: str) -> str:
    return (f'<div class="card"><div class="k" style="color:{color}">{kind}</div>'
            f"<h4>{title}</h4><p>{body}</p></div>")


def bars(preds, color):
    if not preds:
        return '<div class="lead">Type something to see predictions.</div>'
    top=preds[0][1] or 1
    return "".join(
        f'<div class="pbar"><span class="w">{html.escape(w)}</span>'
        f'<span class="t"><b style="width:{p/top*100:.1f}%;background:{color}"></b></span>'
        f'<span class="v">{p*100:.1f}%</span></div>'
        for w, p in preds
    )


def set_prompt(text):
    st.session_state.prompt=text


st.markdown(
    f"""
    <div class="hero">
      <div class="eyebrow">Sequence modelling · Recurrent networks</div>
      <h1>LSTM: <span class="b">Base</span> vs <span class="m">Modified</span></h1>
      <p class="lead">A standard LSTM cell next to a modified one whose gates can see the
      memory they control, whose cell state is normalised, and whose layers are linked by
      a residual skip. Watch a single time step play out, stage by stage.</p>
      <span class="pill" style="border-color:{PEEK};color:{PEEK}">peephole connections</span>
      <span class="pill" style="border-color:{MOD};color:{MOD}">LayerNorm on cₜ</span>
      <span class="pill" style="border-color:{RES};color:{RES}">residual skip</span>
    </div>
    """,
    unsafe_allow_html=True,
)

sec("01", "Why change the LSTM")
st.markdown(
    '<div class="cards">'
    + card("Problem", BASE, "Gates are blind to memory",
           "In a standard LSTM the gates only see xₜ and hₜ₋₁, so they must guess what the cell holds.")
    + card("Problem", BASE, "Cell scale can drift",
           "Over long sequences the cell state can grow or shrink, which makes training unstable.")
    + card("Problem", BASE, "Deep stacks are hard to train",
           "Gradients have to pass through every layer's recurrence on the way back.")
    + card("Fix", MOD, "Peek, normalise, skip",
           "Peepholes give gates a view of the cell, LayerNorm steadies it, and a residual lets gradients bypass a layer.")
    + "</div>",
    unsafe_allow_html=True,
)

sec("02", "The equations")
c1, c2=st.columns(2, gap="large")
with c1:
    st.markdown(f'<div class="eqhead"><i style="background:{BASE}"></i>Base LSTM</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.latex(r"f_t=\sigma(W_f x_t+U_f h_{t-1}+b_f)")
        st.latex(r"i_t=\sigma(W_i x_t+U_i h_{t-1}+b_i)")
        st.latex(r"g_t=\tanh(W_g x_t+U_g h_{t-1}+b_g)")
        st.latex(r"c_t=f_t\odot c_{t-1}+i_t\odot g_t")
        st.latex(r"o_t=\sigma(W_o x_t+U_o h_{t-1}+b_o)")
        st.latex(r"h_t=o_t\odot\tanh(c_t)")
with c2:
    st.markdown(f'<div class="eqhead"><i style="background:{MOD}"></i>Modified LSTM</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.latex(r"f_t=\sigma(W_f x_t+U_f h_{t-1}+\tanh(V_f c_{t-1})+b_f)")
        st.latex(r"i_t=\sigma(W_i x_t+U_i h_{t-1}+\tanh(V_i c_{t-1})+b_i)")
        st.latex(r"g_t=\tanh(W_g x_t+U_g h_{t-1}+b_g)")
        st.latex(r"c_t=f_t\odot c_{t-1}+i_t\odot g_t")
        st.latex(r"o_t=\sigma(W_o x_t+U_o h_{t-1}+\tanh(V_o c_t)+b_o)")
        st.latex(r"h_t=o_t\odot\tanh(\mathrm{LN}(c_t))+x_t")

sec("03", "What actually differs")
render_architectures(height=900)

sec("04", "Try it: next-word prediction")

EXAMPLES=["the quick brown", "once upon a", "i would like to", "in the beginning"]
st.session_state.setdefault("prompt", EXAMPLES[0])

st.text_input("Prompt", key="prompt", placeholder="Type a few words…")
ex_cols=st.columns(len(EXAMPLES))
for col, ex in zip(ex_cols, EXAMPLES):
    col.button(ex, key=f"ex_{ex}", on_click=set_prompt, args=(ex,), use_container_width=True)

s1, s2, s3=st.columns([2, 2, 1])
k=s1.slider("Top-k words", 3, 10, 5)
temp=s2.slider("Temperature", 0.3, 2.0, 1.0, 0.1)
punct=s3.checkbox("Show punctuation", value=False)

try:
    base_p, mod_p=load_pair()
    if base_p is None or mod_p is None:
        missing=[n for n, p in (("base.pt", base_p), ("modified.pt", mod_p)) if p is None]
        st.warning(f"Missing checkpoint(s) in {C.MODEL_DIR}/: {', '.join(missing)}. Run train.py first.")
    else:
        prompt=st.session_state.prompt
        pb, tb=base_p.top(prompt, k, temp, punct)
        pm, tm=mod_p.top(prompt, k, temp, punct)

        r1, r2=st.columns(2, gap="large")
        for col, name, color, pred, preds, ms in [
            (r1, "Base LSTM", BASE, base_p, pb, tb),
            (r2, "Modified LSTM", MOD, mod_p, pm, tm),
        ]:
            with col:
                st.markdown(
                    f'<div class="eqhead"><i style="background:{color}"></i>{name}'
                    f'<small>{ms:.1f} ms</small></div>',
                    unsafe_allow_html=True,
                )
                with st.container(border=True):
                    st.markdown(bars(preds, color), unsafe_allow_html=True)
                    if preds:
                        cont=greedy(pred, prompt, 8, punct)
                        st.markdown(
                            f'<div class="gen"><span style="color:#6B7183">{html.escape(prompt)}</span> '
                            f'<span style="color:{color}">{html.escape(cont)}</span></div>',
                            unsafe_allow_html=True,
                        )

        if pb and pm:
            overlap={w for w, _ in pb} & {w for w, _ in pm}
            agree="agree" if pb[0][0] == pm[0][0] else "disagree"
            st.markdown(
                f'<span class="pill">top-1: models {agree}</span>'
                f'<span class="pill">{len(overlap)}/{k} words shared</span>',
                unsafe_allow_html=True,
            )
        elif not pb:
            st.info("No known words in the prompt yet. Try typing a few words.")
except Exception as e:
    st.warning(f"Could not run the models: {type(e).__name__}: {e}")

sec("05", "Summary of changes")
st.markdown(
    '<div class="cards">'
    + card("New", PEEK, "Peepholes", "Forget and input gates read tanh(V·cₜ₋₁). The output gate reads tanh(Vₒ·cₜ).")
    + card("New", MOD, "LayerNorm", "Applied to cₜ before the output tanh, keeping its scale stable.")
    + card("New", RES, "Residual skip", "The layer input is added to hₜ so gradients can skip a whole layer.")
    + "</div>",
    unsafe_allow_html=True,
)

st.markdown('<div class="foot">LSTM · Base vs Modified</div>', unsafe_allow_html=True)