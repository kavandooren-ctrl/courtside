"""The centre-hung arena scoreboard: an N-sided rotating prism, one game per face (pure HTML/CSS/JS)."""
import html, json

SHORT = {"D_ELO": "Elo", "D_WINPCT": "Record", "D_NET10": "Form L10", "D_NETSEASON": "Net rating", "D_MARGIN10": "Margins L10",
         "D_REST": "Rest", "D_B2B": "Back-to-back", "D_G7": "Schedule load", "D_KM10D": "Travel", "D_KM_LAST": "Travel",
         "D_TZ_SHIFT": "Time zones", "D_MISSMIN": "Missing players", "D_ROSTER": "Roster strength", "D_MISSIMPACT": "Missing stars",
         "H_HOMEWINPCT": "Home record", "A_ROADWINPCT": "Road record", "ALTITUDE": "Altitude", "H2H": "Season series",
         "D_SOS10": "Schedule strength", "D_CONFRANK": "Standings", "D_GB10": "Playoff race", "D_ORTG10": "Offense",
         "D_DRTG10": "Defense", "D_EFG10": "Shooting", "D_OPP3LUCK": "3P luck", "D_TANK": "Tanking", "GAMENUM": "Season stage"}


SHORT.update({"D_ORBP10": "Off. rebounding", "D_TOVP10": "Turnovers", "D_FTR10": "Free throws", "D_PACE10": "Pace",
              "D_THREERATE10": "3PT volume", "D_PAINTSHARE10": "Paint scoring", "D_FASTBREAK10": "Fast breaks",
              "D_BENCHSHARE10": "Bench", "D_ASTRATE10": "Ball movement", "D_SECONDCH10": "2nd chances", "D_OWN3LUCK": "3P luck",
              "LASTMEET": "Last meeting", "PLAYOFF": "Playoffs"})


def lum(h):
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def bright(pair):
    """Team colour that reads on a black LED panel."""
    c = max(pair, key=lum)
    return c if lum(c) > 0.18 else "#9fb4d9"


def short(f):
    return SHORT.get(f, f.replace("D_", "").title())


def render(games: list, height=600) -> str:
    data = json.dumps(games)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=DotGothic16&family=Oswald:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{{--amber:#ffb000;--red:#ff3b30;--led-bg:#070707;--dim:#6b5a2e}}
*{{box-sizing:border-box}} body{{margin:0;background:transparent;font-family:Oswald,sans-serif;color:#eee;overflow:hidden}}
.arena{{position:relative;height:{height}px;border-radius:14px;overflow:hidden;
  background:radial-gradient(ellipse at 50% -10%,rgba(255,220,150,.18),transparent 55%),
  radial-gradient(ellipse at 15% 0%,rgba(255,255,255,.07),transparent 40%),radial-gradient(ellipse at 85% 0%,rgba(255,255,255,.07),transparent 40%),
  linear-gradient(#05060a,#0b0d14 60%,#151826)}}
.crowd{{position:absolute;bottom:0;left:0;right:0;height:120px;opacity:.35;
  background:radial-gradient(circle at 10px 10px,#2a2f45 3px,transparent 4px) 0 0/22px 18px,
  radial-gradient(circle at 5px 14px,#1d2133 3px,transparent 4px) 0 0/17px 21px}}
.cable{{position:absolute;top:0;width:2px;height:70px;background:linear-gradient(#333,#777)}}
.stage{{position:absolute;top:60px;left:50%;width:min(560px,86vw);height:370px;transform:translateX(-50%);perspective:1600px}}
.prism{{position:absolute;inset:0;transform-style:preserve-3d;transition:transform .9s cubic-bezier(.2,.7,.2,1)}}
.face{{position:absolute;inset:0;backface-visibility:hidden;border:6px solid #1a1a1a;border-radius:8px;padding:14px 18px;
  background:radial-gradient(#222 1px,transparent 1.6px) 0 0/5px 5px,var(--led-bg);box-shadow:0 0 0 2px #333,0 20px 60px rgba(0,0,0,.7)}}
.top{{display:flex;justify-content:space-between;font-family:'DotGothic16',monospace;color:var(--amber);font-size:14px;letter-spacing:1px}}
.live{{color:var(--red);animation:blink 1.2s infinite}} @keyframes blink{{50%{{opacity:.35}}}}
.teams{{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;margin-top:10px}}
.tm{{text-align:center}} .ab{{font-size:46px;font-weight:700;letter-spacing:2px;line-height:1}}
.pct{{font-family:'DotGothic16',monospace;font-size:64px;line-height:1;color:var(--amber);text-shadow:0 0 12px rgba(255,176,0,.7)}}
.sm{{font-family:'DotGothic16',monospace;font-size:13px;color:#bba;letter-spacing:1px}}
.vs{{font-family:'DotGothic16',monospace;color:#777;font-size:18px;padding:0 8px;text-align:center}}
.tug{{height:12px;border-radius:6px;margin:12px 0 6px;overflow:hidden;display:flex;border:1px solid #333}}
.mk{{position:relative;height:0}} .mk span{{position:absolute;top:-22px;width:2px;height:16px;background:#fff;box-shadow:0 0 6px #fff}}
.tags{{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}}
.tag{{font-family:'DotGothic16',monospace;font-size:12px;padding:2px 8px;border:1px solid #444;border-radius:3px;color:#ddd}}
.times{{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;margin-top:10px;font-family:'DotGothic16',monospace;font-size:13px;color:#bba}}
.times b{{color:var(--amber);font-weight:400}}
.nav{{position:absolute;top:225px;width:100%;display:flex;justify-content:space-between;padding:0 14px;pointer-events:none}}
.nav button{{pointer-events:auto;background:rgba(255,176,0,.12);border:1px solid var(--amber);color:var(--amber);width:42px;height:42px;
  border-radius:50%;font-size:20px;cursor:pointer}}
.dots{{position:absolute;bottom:26px;width:100%;text-align:center;font-family:'DotGothic16',monospace;color:var(--amber);font-size:14px}}
.dots span{{cursor:pointer;padding:0 5px;opacity:.4}} .dots span.on{{opacity:1}}
</style></head><body><div class="arena"><div class="crowd"></div>
<div class="cable" style="left:calc(50% - 200px)"></div><div class="cable" style="left:calc(50% + 200px)"></div>
<div class="stage"><div class="prism" id="p"></div></div>
<div class="nav"><button id="prev" aria-label="Previous game">◀</button><button id="next" aria-label="Next game">▶</button></div>
<div class="dots" id="dots"></div></div>
<script>
const G={data}; const p=document.getElementById('p'); const n=Math.max(G.length,1);
const W=Math.min(560,window.innerWidth*.86); const R=n<3?W:(W/2)/Math.tan(Math.PI/n);
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
G.forEach((g,i)=>{{
  const f=document.createElement('div'); f.className='face';
  f.style.transform=n<3?`translateZ(${{i?-9999:0}}px)`:`rotateY(${{i*360/n}}deg) translateZ(${{R}}px)`;
  const ph=g.p, pa=1-g.p, st=g.status==='LIVE'?`<span class="live">● LIVE · ${{esc(g.clock)}}</span>`:esc(g.status_text);
  const score=g.status==='PRE'?'':`<div class="sm" style="text-align:center;margin-top:4px;font-size:22px;color:#fff">${{g.away_pts}} – ${{g.home_pts}}</div>`;
  f.innerHTML=`<div class="top"><span>${{st}}</span><span>${{esc(g.label)}}</span></div>
   <div class="teams"><div class="tm"><div class="ab" style="color:${{g.away_c}}">${{g.away}}</div><div class="pct">${{Math.round(pa*100)}}%</div>
   <div class="sm">${{esc(g.away_name)}}</div></div><div class="vs">@</div>
   <div class="tm"><div class="ab" style="color:${{g.home_c}}">${{g.home}}</div><div class="pct">${{Math.round(ph*100)}}%</div>
   <div class="sm">${{esc(g.home_name)}}</div></div></div>${{score}}
   <div class="tug"><div style="width:${{pa*100}}%;background:${{g.away_c}}"></div><div style="flex:1;background:${{g.home_c}}"></div></div>
   ${{g.market!=null?`<div class="mk"><span style="left:${{(1-g.market)*100}}%"></span></div><div class="sm">▮ market: ${{g.home}} ${{Math.round(g.market*100)}}% · edge ${{g.edge>0?'+':''}}${{g.edge}} pts</div>`:''}}
   <div class="tags">${{g.tags.map(t=>`<span class="tag">${{esc(t)}}</span>`).join('')}}</div>
   <div class="times"><span>Brussels</span><b>${{esc(g.t_bru)}}</b><span>Local · ${{esc(g.city)}}</span><b>${{esc(g.t_loc)}}</b></div>`;
  p.appendChild(f);}});
let k=0; try{{k=Math.min(n-1,+localStorage.getItem('cs_face')||0)}}catch(e){{}}
const dots=document.getElementById('dots');
G.forEach((g,i)=>{{const s=document.createElement('span');s.textContent=g.away+'@'+g.home;s.onclick=()=>go(i);dots.appendChild(s)}});
function go(i){{k=(i+n)%n; p.style.transform=n<3?'':`translateZ(${{-R}}px) rotateY(${{-k*360/n}}deg)`;
  if(n<3)[...p.children].forEach((c,j)=>c.style.transform=`translateZ(${{j===k?0:-9999}}px)`);
  [...dots.children].forEach((d,j)=>d.className=j===k?'on':''); try{{localStorage.setItem('cs_face',k)}}catch(e){{}}}}
document.getElementById('prev').onclick=()=>go(k-1); document.getElementById('next').onclick=()=>go(k+1);
let x0=null; document.addEventListener('touchstart',e=>x0=e.touches[0].clientX); document.addEventListener('touchend',e=>{{if(x0==null)return;const d=e.changedTouches[0].clientX-x0;if(Math.abs(d)>40)go(k+(d<0?1:-1));x0=null}});
document.addEventListener('keydown',e=>{{if(e.key==='ArrowRight')go(k+1);if(e.key==='ArrowLeft')go(k-1)}});
go(k);
</script></body></html>"""
