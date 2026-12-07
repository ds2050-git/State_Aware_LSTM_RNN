import streamlit as st

from src.arch_diagram import render_architectures

st.set_page_config(
    page_title="LSTM: Base vs Modified",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE, MOD, PEEK, RES = "#6EE7F9", "#FFB020", "#C084FC", "#34D399"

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
    .eqbox {{background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.08);border-radius:16px;padding:.8rem 1rem}}
    .stMarkdown .katex {{color:#E4E7F0;font-size:1.05em}}

    .pill {{display:inline-block;font:600 .72rem 'JetBrains Mono',monospace;padding:.28rem .7rem;border-radius:99px;
            border:1px solid rgba(255,255,255,.14);color:#C9CDDA;margin:0 .4rem .4rem 0}}
    .foot {{margin-top:3rem;color:#6B7183;font:.75rem 'JetBrains Mono',monospace;text-align:center}}
    </style>
    """,
    unsafe_allow_html=True,
)


def sec(num: str, title: str) -> None:
    """Numbered section heading."""
    st.markdown(
        f'<div class="sec"><span class="num">{num}</span><span class="ttl">{title}</span></div>',
        unsafe_allow_html=True,
    )


def card(kind: str, color: str, title: str, body: str) -> str:
    return (f'<div class="card"><div class="k" style="color:{color}">{kind}</div>'
            f"<h4>{title}</h4><p>{body}</p></div>")

 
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
c1, c2 = st.columns(2, gap="large")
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
 
sec("04", "Summary of changes")
st.markdown(
    '<div class="cards">'
    + card("New", PEEK, "Peepholes", "Forget and input gates read tanh(V·cₜ₋₁). The output gate reads tanh(Vₒ·cₜ).")
    + card("New", MOD, "LayerNorm", "Applied to cₜ before the output tanh, keeping its scale stable.")
    + card("New", RES, "Residual skip", "The layer input is added to hₜ so gradients can skip a whole layer.")
    + "</div>",
    unsafe_allow_html=True,
)

st.markdown('<div class="foot">LSTM · Base vs Modified</div>', unsafe_allow_html=True)
