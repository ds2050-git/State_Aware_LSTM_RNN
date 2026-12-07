from functools import lru_cache

PAGE = r"""<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700&family=Instrument+Sans:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;background:transparent;color:#C9CDDA;font-family:'Instrument Sans',sans-serif}
.bar{display:flex;flex-wrap:wrap;align-items:center;gap:12px 22px;margin-bottom:14px}
.btn{font:600 .8rem 'JetBrains Mono',monospace;color:#F4F5F9;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.14);border-radius:99px;padding:.5rem 1rem;cursor:pointer}
.btn:hover{border-color:#FFB020}
.spd{display:flex;align-items:center;gap:10px;font:.76rem 'JetBrains Mono',monospace;color:#8A90A2}
.spd input{accent-color:#FFB020;width:120px}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin-left:auto;font:.72rem 'JetBrains Mono',monospace;color:#8A90A2}
.legend i{display:inline-block;width:16px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(480px,1fr));gap:16px}
.panel{background:linear-gradient(160deg,rgba(255,255,255,.055),rgba(255,255,255,.02));border:1px solid rgba(255,255,255,.09);border-radius:18px;padding:1rem 1rem 1.1rem}
.ph{margin-bottom:.4rem}
.pt{font:700 1.25rem 'Fraunces',serif;color:#F4F5F9}
.pt i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:10px;background:var(--a);box-shadow:0 0 14px var(--a)}
.tag{font:.68rem 'JetBrains Mono',monospace;color:#8A90A2;letter-spacing:.05em;margin-top:2px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{font-family:'JetBrains Mono',monospace;fill:#F4F5F9;font-size:13px}
svg text.sub{font-size:10px;fill:#8A90A2}
.n{opacity:.35;transition:opacity .4s;cursor:help}
.n.on{opacity:1}
.n>rect,.n>circle{fill:#121622;stroke:#4A5063;stroke-width:2;transition:stroke .4s,filter .4s}
.n.on>rect,.n.on>circle{stroke:var(--a);filter:drop-shadow(0 0 6px var(--a))}
.n.peek.on>rect{stroke:#C084FC;filter:drop-shadow(0 0 6px #C084FC)}
.n.res.on>circle{stroke:#34D399;filter:drop-shadow(0 0 6px #34D399)}
.badge rect{fill:#C084FC}.badge text{fill:#08090D;font-size:8px;font-weight:600}
.dot{fill:var(--a);opacity:.3;transition:opacity .4s}.dot.peek{fill:#C084FC}.dot.on{opacity:1}
.e{fill:none;stroke-width:2.2;opacity:.18;transition:opacity .4s}
.e.main{stroke:var(--a)}.e.peek{stroke:#C084FC}.e.res{stroke:#34D399}.e.loop{stroke:#8A90A2}
.e.on{opacity:1;stroke-dasharray:7 6;animation:dash .7s linear infinite}
@keyframes dash{to{stroke-dashoffset:-13}}
.p{opacity:0;transition:opacity .4s;pointer-events:none}.p.on{opacity:1}
.p.main{fill:var(--a)}.p.peek{fill:#C084FC}.p.res{fill:#34D399}.p.loop{fill:#C9CDDA}
.lb{font-size:10px!important;fill:#8A90A2!important}
.chips{display:flex;flex-wrap:wrap;gap:7px;margin-top:.7rem}
.chips button{font:600 .72rem 'JetBrains Mono',monospace;color:#A5ABBC;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.1);border-radius:99px;padding:.35rem .75rem;cursor:pointer}
.chips button.act{color:#08090D;background:var(--a);border-color:var(--a)}
.cap{margin-top:.7rem;border-left:3px solid var(--a);background:rgba(255,255,255,.04);padding:.7rem .9rem;border-radius:0 12px 12px 0;font-size:.9rem;line-height:1.5;min-height:4.2rem}
.cap b{color:#F4F5F9;margin-right:.5rem}
#tip{position:fixed;z-index:9;max-width:280px;padding:.55rem .75rem;border-radius:10px;background:#0E1017;border:1px solid rgba(255,255,255,.16);color:#E4E7F0;font-size:.8rem;line-height:1.4;pointer-events:none;opacity:0;transition:opacity .15s}
@media (prefers-reduced-motion:reduce){.e.on{animation:none}.p{display:none}}
</style></head><body>
<div class="bar">
  <button id="play" class="btn">❚❚ Pause</button>
  <label class="spd">Step time <input id="spd" type="range" min="1200" max="4400" step="200" value="2800"><span id="spdv">2.8s</span></label>
  <div class="legend"><span><i style="background:#6EE7F9"></i>base</span><span><i style="background:#FFB020"></i>modified</span><span><i style="background:#C084FC"></i>memory peek</span><span><i style="background:#34D399"></i>residual</span><span><i style="background:#8A90A2"></i>recurrence</span></div>
</div>
<div class="grid">
<section class="panel" style="--a:#6EE7F9"><div class="ph"><div class="pt"><i></i>Base LSTM</div><div class="tag">GATES SEE xₜ AND hₜ₋₁ ONLY</div></div><div id="svg-base"></div><div class="chips" id="chips-base"></div><div class="cap" id="cap-base"></div></section>
<section class="panel" style="--a:#FFB020"><div class="ph"><div class="pt"><i></i>Modified LSTM</div><div class="tag">PEEPHOLES · LAYERNORM · RESIDUAL</div></div><div id="svg-mod"></div><div class="chips" id="chips-mod"></div><div class="cap" id="cap-mod"></div></section>
</div>
<div id="tip"></div>
<script>
const STEPS={
 base:[['Read','xₜ and hₜ₋₁ are joined and broadcast to every gate.'],
  ['Gate','Forget, input, output (σ) and candidate (tanh) are computed from that vector only. None can see inside the cell.'],
  ['Update cell','cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ. Forget erases, input writes.'],
  ['Emit','hₜ = oₜ ⊙ tanh(cₜ) goes up and loops back as hₜ₋₁.']],
 mod:[['Read','xₜ and hₜ₋₁ are joined and broadcast to every gate.'],
  ['Peek','cₜ₋₁ goes through tanh(V·c) and is offered to the forget and input gates.'],
  ['Gate and write','Gates decide with xₜ, hₜ₋₁ and a view of the memory, then cₜ = f ⊙ cₜ₋₁ + i ⊙ g.'],
  ['Normalise','The fresh cₜ goes through LayerNorm and the output gate peeks at tanh(Vₒ·cₜ).'],
  ['Emit','hₜ = o ⊙ tanh(LN(cₜ)) plus a residual skip from the layer input, then up and back as hₜ₋₁.']]};

function make(mod){
 const k=mod?'mod':'base';let E='',P='',N='',n=0;
 const S=a=>a.join(' ');
 const len=d=>{let t=0,x=0,y=0;(d.match(/[MHV][^MHV]*/g)||[]).forEach(s=>{const c=s[0],v=+s.slice(1).trim().split(/[\s,]+/)[1-0===0?0:0],u=s.slice(1).trim().split(/[\s,]+/).map(Number);
  if(c=='M'){x=u[0];y=u[1]}else if(c=='H'){t+=Math.abs(u[0]-x);x=u[0]}else{t+=Math.abs(u[0]-y);y=u[0]}});return t};
 const e=(d,st,kind='main',arrow=true)=>{const id=k+'e'+n++;
  E+=`<path id="${id}" class="e ${kind}" data-s="${S(st)}" d="${d}"${arrow?` marker-end="url(#ah-${kind}-${k})"`:''}/>`;
  P+=`<circle class="p ${kind}" data-s="${S(st)}" r="3.4"><animateMotion dur="${Math.min(4,Math.max(.8,len(d)/150)).toFixed(2)}s" repeatCount="indefinite"><mpath href="#${id}"/></animateMotion></circle>`};
 const badge=(x,y)=>`<g class="badge"><rect x="${x}" y="${y}" width="30" height="14" rx="7"/><text x="${x+15}" y="${y+7.5}" text-anchor="middle" dominant-baseline="central">NEW</text></g>`;
 const box=(cx,cy,w,h,t,st,tip,o={})=>{const x=cx-w/2,y=cy-h/2;
  N+=`<g class="n ${o.kind||''}" data-s="${S(st)}" data-tip="${tip}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="9"/>`+
   `<text x="${cx}" y="${o.sub?cy-5:cy}" font-size="${o.fs||13}" text-anchor="middle" dominant-baseline="central">${t}</text>`+
   (o.sub?`<text class="sub" x="${cx}" y="${cy+11}" text-anchor="middle" dominant-baseline="central">${o.sub}</text>`:'')+
   (o.nw?badge(x+w-24,y-9):'')+`</g>`};
 const op=(cx,cy,sym,st,tip,o={})=>{N+=`<g class="n ${o.kind||''}" data-s="${S(st)}" data-tip="${tip}"><circle cx="${cx}" cy="${cy}" r="${o.r||14}"/><text x="${cx}" y="${cy+1}" font-size="18" text-anchor="middle" dominant-baseline="central">${sym}</text>${o.nw?badge(cx+4,cy-24):''}</g>`};
 const dot=(cx,cy,st,kind='main')=>{N+=`<circle class="dot ${kind}" data-s="${S(st)}" cx="${cx}" cy="${cy}" r="4.5"/>`};
 const txt=(x,y,t)=>{N+=`<text class="lb" x="${x}" y="${y}" text-anchor="middle">${t}</text>`};

 const R=[1],G=mod?[3]:[2],CELL=[3],OUT=mod?[5]:[4],PRE=mod?[4]:[4];
 // input + bus
 box(70,400,100,34,'[xₜ, hₜ₋₁]',R,'xₜ is the token embedding (or output of the layer below). hₜ₋₁ is the previous hidden state. Joined and sent to every gate.');
 e('M120 400 H400',R,'main',false);
 [120,210,300,400].forEach(x=>e(`M${x} 400 V320`,R));
 // gates
 const pk=mod?' + tanh(V·cₜ₋₁)':'';
 box(120,300,56,40,'σ',mod?[2,3]:G,'Forget gate: how much old memory to keep.'+(mod?' Also reads cₜ₋₁ via tanh(V·c).':' Must guess what the cell holds from hₜ₋₁ alone.'),{sub:'forget',fs:18});
 box(210,300,56,40,'σ',mod?[2,3]:G,'Input gate: how much of the candidate to write.'+(mod?' Also reads cₜ₋₁ via tanh(V·c).':''),{sub:'input',fs:18});
 box(300,300,56,40,'tanh',G,'Candidate gₜ: new content proposed for the cell.',{sub:'cand.',fs:13});
 box(400,300,56,40,'σ',mod?[4,5]:[2,4],'Output gate: how much of the cell to expose as hₜ.'+(mod?' Peeks at the fresh cₜ via tanh(Vₒ·cₜ).':''),{sub:'output',fs:18});
 e('M120 280 V84',G); e('M210 280 V190 H239',G); e('M300 280 V190 H271',G);
 // cell rail
 box(50,70,64,28,'cₜ₋₁',mod?[2,3]:CELL,'Cell state from the previous step: the long-term memory.');
 e('M82 70 H104',CELL); e('M136 70 H239',CELL); e('M255 176 V84',CELL); e('M271 70 H533',CELL);
 op(120,70,'×',CELL,'fₜ ⊙ cₜ₋₁: scales old memory. 0 erases, 1 keeps.');
 op(255,190,'×',CELL,'iₜ ⊙ gₜ: the part of the candidate that gets written.');
 op(255,70,'+',CELL,'cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ');
 box(565,70,64,28,'cₜ',[3,4],'Updated cell state, passed to the next time step.');
 e('M565 56 V24 H50 V56',CELL,'loop'); txt(300,18,'cₜ → cₜ₋₁ (next step)');
 // output path
 dot(400,70,PRE);
 if(mod){
  e('M400 70 V97',PRE); box(400,110,80,26,'LayerNorm',PRE,'LayerNorm on the cell before the output gate multiplies it. Keeps the scale of cₜ stable over long sequences.',{fs:11,nw:true});
  e('M400 123 V133',PRE);
 } else e('M400 70 V133',PRE);
 box(400,150,52,34,'tanh',PRE.concat(OUT),'Squashes the cell into (-1, 1).');
 e('M400 167 V201',OUT);
 op(400,215,'×',OUT,'oₜ ⊙ tanh('+(mod?'LN(cₜ)':'cₜ')+')');
 e('M400 280 V229',OUT);
 if(mod){
  // peepholes
  dot(92,70,[2],'peek'); e('M92 70 V177',[2],'peek');
  box(62,190,100,26,'tanh(V·cₜ₋₁)',[2],'Memory window: the old cell, squashed by tanh, is added into the forget and input gate pre-activations.',{fs:11,kind:'peek',nw:true});
  e('M50 203 V300 H92',[2,3],'peek'); e('M80 203 V256 H158 V300 H182',[2,3],'peek');
  dot(490,70,[4],'peek'); e('M490 70 V97',[4],'peek');
  box(490,110,84,26,'tanh(Vₒ·cₜ)',[4],'The output gate looks at the fresh cell cₜ (not cₜ₋₁) through its own window.',{fs:11,kind:'peek',nw:true});
  e('M490 123 V300 H428',[4,5],'peek');
  // residual
  e('M414 215 H442',OUT); op(455,215,'+',OUT,'Residual connection: the layer input is added to hₜ so gradients can skip a whole layer.',{r:13,kind:'res',nw:true});
  e('M468 215 H535',OUT);
  e('M50 417 V458 H455 V228',OUT,'res'); txt(250,472,'residual skip (layer input)');
 } else e('M414 215 H535',OUT);
 box(565,215,60,34,'hₜ',OUT,'Hidden state: goes to the next layer and the logit head, and loops back as hₜ₋₁.');
 e('M565 232 V440 H70 V417',OUT,'loop'); txt(320,434,'hₜ → hₜ₋₁ (next step)');
 const mk=[['main',mod?'#FFB020':'#6EE7F9'],['peek','#C084FC'],['res','#34D399'],['loop','#8A90A2']].map(([a,c])=>`<marker id="ah-${a}-${k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="${c}"/></marker>`).join('');
 return `<svg id="s-${k}" viewBox="0 0 600 ${mod?482:450}" xmlns="http://www.w3.org/2000/svg" role="img"><defs>${mk}</defs>${E}${P}${N}</svg>`;
}

const keys=['base','mod'],cur={base:0,mod:0},pinned={base:false,mod:false};
let playing=true,gap=2800,timer=null;const playBtn=document.getElementById('play');
keys.forEach(k=>document.getElementById('svg-'+k).innerHTML=make(k==='mod'));
function apply(k){
 const st=STEPS[k],i=cur[k],s=String(i+1);
 document.getElementById('s-'+k).querySelectorAll('[data-s]').forEach(el=>el.classList.toggle('on',i<0||el.dataset.s.split(' ').includes(s)));
 document.querySelectorAll('#chips-'+k+' button').forEach((b,j)=>b.classList.toggle('act',i<0?j===st.length:j===i));
 document.getElementById('cap-'+k).innerHTML=i<0?'<b>All paths</b>Every connection is lit at once.':'<b>'+(i+1)+'. '+st[i][0]+'</b>'+st[i][1];
}
function tick(){keys.forEach(k=>{if(pinned[k])return;cur[k]=cur[k]<0?0:(cur[k]+1)%STEPS[k].length;apply(k)})}
function start(){clearInterval(timer);timer=setInterval(tick,gap)}
function setPlaying(p){playing=p;playBtn.textContent=p?'❚❚ Pause':'▶ Play';if(p){keys.forEach(k=>pinned[k]=false);start()}else clearInterval(timer)}
keys.forEach(k=>{const box=document.getElementById('chips-'+k);
 STEPS[k].concat([['All']]).forEach((s,j)=>{const b=document.createElement('button');
  b.textContent=j<STEPS[k].length?(j+1)+' '+s[0]:'All';
  b.onclick=()=>{cur[k]=j<STEPS[k].length?j:-1;pinned[k]=true;apply(k)};box.appendChild(b)});apply(k)});
playBtn.onclick=()=>setPlaying(!playing);
document.getElementById('spd').oninput=e=>{gap=+e.target.value;document.getElementById('spdv').textContent=(gap/1000).toFixed(1)+'s';if(playing)start()};
const tip=document.getElementById('tip');
document.addEventListener('mouseover',e=>{const t=e.target.closest&&e.target.closest('[data-tip]');if(t){tip.textContent=t.dataset.tip;tip.style.opacity=1}else tip.style.opacity=0});
document.addEventListener('mousemove',e=>{if(tip.style.opacity!=='1')return;tip.style.left=Math.max(8,Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8))+'px';tip.style.top=(e.clientY+18)+'px'});
start();
</script></body></html>"""


@lru_cache(maxsize=1)
def page_html():
    return PAGE


def render_architectures(height=900):
    """Render both animated diagrams side by side on one page."""
    import streamlit.components.v1 as components
    components.html(page_html(), height=height, scrolling=True)
