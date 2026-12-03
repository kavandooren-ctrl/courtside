"""The centre-hung arena scoreboard: one game per screen, neighbouring games dimmed at the sides (pure HTML/CSS/JS)."""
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


def lift(h, target=0.32):
    """Same hue, lightened until it reads on a black LED panel."""
    r, g, b = (int(h[i:i + 2], 16) for i in (1, 3, 5))
    for _ in range(20):
        if lum(f"#{r:02x}{g:02x}{b:02x}") >= target:
            break
        r, g, b = (int(v + (255 - v) * 0.15) for v in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def bright(pair):
    return lift(pair[0])


def short(f):
    return SHORT.get(f, f.replace("D_", "").title())


TIPS = {
    "wp": "Model's pre-game chance that each team wins (live games: updated from the score and clock every 15 s).",
    "market": "Bookmakers' chance (DraftKings odds, their margin removed). White tick on the bar.",
    "edge": "Model minus bookmakers, in percentage points, for the home team.",
    "series": "Head-to-head wins this season between these two teams.",
    "out": "Injured players listed Out or Doubtful, the 3 with the biggest impact on the prediction.",
    "Record": "Wins-losses this season.", "Last 10": "Wins-losses in the last 10 games.",
    "Home": "Home team's record at home this season.", "Road": "Away team's record on the road this season.",
    "Streak": "Current run of wins (W) or losses (L).",
    "Elo": "Strength rating: ~1500 is average, 1600+ is a contender. Moves after every game.",
    "Net rtg L10": "Points scored minus allowed per 100 possessions, last 10 games.",
    "Rest": "Days off since the last game (0 = back-to-back).",
}


def render(games: list, height=660) -> str:
    data = json.dumps(games); tips = json.dumps(TIPS)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=DotGothic16&family=Oswald:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{{--amber:#ffb000;--red:#ff3b30;--led-bg:#070707}}
*{{box-sizing:border-box}} body{{margin:0;background:transparent;font-family:Oswald,sans-serif;color:#eee;overflow:hidden}}
.arena{{position:relative;height:{height}px;overflow:hidden}}
.crowd{{position:absolute;bottom:0;left:0;right:0;height:110px;opacity:.35;
  background:radial-gradient(circle at 10px 10px,#2a2f45 3px,transparent 4px) 0 0/22px 18px,
  radial-gradient(circle at 5px 14px,#1d2133 3px,transparent 4px) 0 0/17px 21px;-webkit-mask:linear-gradient(transparent,#000 60%)}}
.cable{{position:absolute;top:0;width:2px;height:40px;background:linear-gradient(#333,#777)}}
.stage{{position:absolute;top:34px;left:0;right:0;height:440px;perspective:1600px}}
.prism{{position:absolute;inset:0;transform-style:preserve-3d}}
.face,.side{{border:6px solid #1a1a1a;border-radius:8px;background:radial-gradient(#222 1px,transparent 1.6px) 0 0/5px 5px,var(--led-bg);
  box-shadow:0 0 0 2px #333,0 20px 60px rgba(0,0,0,.7)}}
.face{{position:absolute;top:0;left:50%;width:min(560px,92vw);height:440px;margin-left:calc(min(560px,92vw) / -2);padding:12px 18px;transition:transform .6s cubic-bezier(.2,.7,.2,1),opacity .6s,filter .6s;cursor:pointer}}
.face.c{{cursor:default;z-index:3}}
.dot{{font-family:'DotGothic16',monospace}}
.top{{display:flex;justify-content:space-between;align-items:center;color:var(--amber);font-size:14px;letter-spacing:1px;min-height:20px}}
.live{{color:var(--red);animation:blink 1.2s infinite}} @keyframes blink{{50%{{opacity:.35}}}}
.teams{{display:grid;grid-template-columns:1fr 86px 1fr;align-items:start;margin-top:4px}}
.tm{{text-align:center}} .ab{{font-size:48px;font-weight:700;letter-spacing:2px;line-height:1}}
.pct{{font-size:62px;line-height:1;color:var(--amber);text-shadow:0 0 12px rgba(255,176,0,.7)}}
.sm{{font-size:13px;color:#bba;letter-spacing:1px}}
.mid{{text-align:center;padding-top:30px;color:#888}} .mid .at{{font-size:20px}}
.outs{{margin-top:6px;font-size:14px;color:#ff8a80;line-height:1.3;min-height:16px}} .outs div{{white-space:nowrap}}
.bar{{display:flex;align-items:center;gap:8px;margin:12px 0 4px}} .bar b{{font-size:14px;font-weight:700}}
.tug{{flex:1;height:12px;border-radius:6px;overflow:hidden;display:flex;position:relative}}
.tick{{position:absolute;top:-4px;width:3px;height:20px;background:#fff;box-shadow:0 0 6px #fff}}
.foot{{position:absolute;left:18px;right:18px;bottom:12px}}
.lbl{{color:var(--amber);font-size:12px;letter-spacing:2px;margin-bottom:2px}}
.times{{display:grid;grid-template-columns:auto 1fr;gap:2px 10px;font-size:13px;color:#bba}} .times b{{color:var(--amber);font-weight:400}}
.q{{display:inline-block;width:14px;height:14px;line-height:13px;border:1px solid currentColor;border-radius:50%;font:10px Oswald,sans-serif;
  text-align:center;cursor:help;position:relative;margin-left:4px;vertical-align:middle;color:#8f8f8f}}
.q:hover::after{{content:attr(data-t);position:absolute;z-index:99;opacity:1;left:50%;top:18px;transform:translateX(-50%);width:210px;padding:7px 9px;
  background:#fff;border:0;border-radius:8px;box-shadow:0 8px 28px rgba(0,0,0,.6);font:13px/1.4 system-ui,sans-serif;color:#111;text-align:left;letter-spacing:0;text-transform:none}}
.side{{position:absolute;top:104px;width:200px;padding:12px 14px;display:none;z-index:2}}
.side h4{{margin:0 0 8px;font-size:26px;letter-spacing:2px;text-align:center}}
.side table{{width:100%;border-collapse:collapse;font-size:13px}} .side td{{padding:3px 0;color:#bba}} .side td+td{{text-align:right;color:var(--amber)}}

#sl{{left:calc(50% - 280px - 225px)}} #sr{{left:calc(50% + 280px + 25px)}}
.nav{{position:absolute;top:484px;left:50%;width:min(560px,100vw);transform:translateX(-50%);display:flex;justify-content:space-between;pointer-events:none}}
.nav button{{pointer-events:auto;background:rgba(255,176,0,.12);border:1px solid var(--amber);color:var(--amber);width:42px;height:42px;border-radius:50%;font-size:20px;cursor:pointer}}
.dots{{position:absolute;top:540px;left:50%;transform:translateX(-50%);width:min(1100px,96%);display:flex;flex-wrap:wrap;justify-content:center;gap:4px 14px;color:var(--amber);font-size:21px;line-height:1.3}}
.dots span{{cursor:pointer;opacity:.4;white-space:nowrap}} .dots span.on{{opacity:1}}
</style></head><body><div class="arena"><div class="crowd"></div>
<div class="cable" style="left:calc(50% - 200px)"></div><div class="cable" style="left:calc(50% + 200px)"></div>
<div class="side dot" id="sl"></div><div class="side dot" id="sr"></div>
<div class="stage"><div class="prism" id="p"></div></div>
<div class="nav"><button id="prev" aria-label="Previous game">◀</button><button id="next" aria-label="Next game">▶</button></div>
<div class="dots dot" id="dots"></div></div>
<script>
const G={data}, TIP={tips}; const p=document.getElementById('p'); const n=Math.max(G.length,1);
const HW=Math.min(560,window.innerWidth*.92)/2;
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
const q=k=>`<span class="q" data-t="${{esc(TIP[k]||k)}}">?</span>`;
const outs=(l,m)=>l.length?`<div>OUT${{q('out')}}</div>`+l.map(x=>`<div>${{esc(x)}}</div>`).join('')+(m>0?`<div style="opacity:.7">+${{m}} more</div>`:''):'';
G.forEach((g,i)=>{{
  const f=document.createElement('div'); f.className='face dot';
  f.onclick=()=>{{if(i!==k)go(i)}};
  const ph=g.p, pa=1-g.p, st=g.status==='LIVE'?`<span class="live">● LIVE · ${{esc(g.clock)}}</span>`:esc(g.status_text);
  const score=g.status==='PRE'?'':`<div style="text-align:center;margin-top:2px;font-size:24px;color:#fff">${{g.away_pts}} – ${{g.home_pts}}</div>`;
  f.innerHTML=`<div class="top"><span>${{st}}</span><span>WIN PROBABILITY${{q('wp')}}</span></div>
   <div class="teams"><div class="tm"><div class="ab" style="color:${{g.away_c}};text-shadow:2px 2px 0 ${{g.away_c2}}55">${{g.away}}</div>
   <div class="pct">${{Math.round(pa*100)}}%</div><div class="sm">${{esc(g.away_name)}}</div><div class="outs">${{outs(g.away_out,g.away_more)}}</div></div>
   <div class="mid"><div class="at">@</div>${{g.series?`<div class="sm" style="margin-top:22px">SERIES${{q('series')}}</div><div style="color:var(--amber);font-size:15px">${{esc(g.series)}}</div>`:''}}</div>
   <div class="tm"><div class="ab" style="color:${{g.home_c}};text-shadow:2px 2px 0 ${{g.home_c2}}55">${{g.home}}</div>
   <div class="pct">${{Math.round(ph*100)}}%</div><div class="sm">${{esc(g.home_name)}}</div><div class="outs">${{outs(g.home_out,g.home_more)}}</div></div></div>${{score}}
   <div class="bar"><b style="color:${{g.away_c}}">${{g.away}}</b><div class="tug"><div style="width:${{pa*100}}%;background:${{g.away_c}};border-top:3px solid ${{g.away_c2}}"></div>
   <div style="flex:1;background:${{g.home_c}};border-top:3px solid ${{g.home_c2}}"></div>${{g.market!=null?`<span class="tick" style="left:${{(1-g.market)*100}}%"></span>`:''}}</div><b style="color:${{g.home_c}}">${{g.home}}</b></div>
   ${{g.market!=null?`<div class="sm" style="text-align:center">MARKET${{q('market')}} ${{g.home}} ${{Math.round(g.market*100)}}% · EDGE${{q('edge')}} ${{g.edge>0?'+':''}}${{g.edge}} PTS</div>`:''}}
   <div class="foot"><div class="lbl">TIP-OFF</div><div class="times"><span>Local · ${{esc(g.city)}}</span><b>${{esc(g.t_loc)}}</b><span>Brussels</span><b>${{esc(g.t_bru)}}</b></div></div>`;
  p.appendChild(f);}});
function side(el,ab,c,stats){{el.innerHTML=`<h4 style="color:${{c}};font-family:Oswald">${{ab}}</h4><table>`+
  stats.map(([k,v])=>`<tr><td>${{esc(k)}}${{q(k)}}</td><td>${{esc(v)}}</td></tr>`).join('')+`</table>`}}
let k=0; try{{k=Math.min(n-1,+localStorage.getItem('cs_face')||0)}}catch(e){{}}
const dots=document.getElementById('dots');
G.forEach((g,i)=>{{const s=document.createElement('span');s.textContent=g.away+'@'+g.home;s.onclick=()=>go(i);dots.appendChild(s)}});
function layout(){{
  // centre screen, then the team boards beside it, then the neighbouring games: dimmed, smaller, never overlapping
  const half=window.innerWidth/2, S=.68, GAP=22, BW=200;
  const boards=half>=HW+GAP+BW+8;
  const inner=boards?HW+GAP+BW:HW;
  const nx=inner+GAP+S*HW+40;                        // centre of a neighbour screen (rotation pulls it in a little)
  const showN=n>1&&nx-S*HW<half-70;                  // only when at least ~70px of it fits on screen
  document.getElementById('sl').style.display=document.getElementById('sr').style.display=boards?'block':'none';
  document.getElementById('sl').style.left=(half-HW-GAP-BW)+'px'; document.getElementById('sr').style.left=(half+HW+GAP)+'px';
  [...p.children].forEach((c,j)=>{{
    let d=j-k; if(d>n/2)d-=n; if(d<-n/2)d+=n;
    c.className='face dot'+(d===0?' c':'');
    if(d===0){{c.style.transform='none';c.style.opacity=1;c.style.filter='none';c.style.pointerEvents='auto'}}
    else if(Math.abs(d)===1&&showN){{c.style.transform=`translateX(${{d*nx}}px) rotateY(${{-d*28}}deg) scale(${{S}})`;
      c.style.opacity=1;c.style.filter='brightness(.3)';c.style.pointerEvents='auto'}}
    else{{c.style.transform=`translateX(${{Math.sign(d)*(nx+300)}}px) scale(.5)`;c.style.opacity=0;c.style.pointerEvents='none'}}
  }});
}}
window.addEventListener('resize',()=>layout());
function go(i){{k=(i+n)%n; layout();
  [...dots.children].forEach((d,j)=>d.className=j===k?'on':''); try{{localStorage.setItem('cs_face',k)}}catch(e){{}}
  const g=G[k]; if(g){{side(document.getElementById('sl'),g.away,g.away_c,g.away_stats);side(document.getElementById('sr'),g.home,g.home_c,g.home_stats)}}}}
document.getElementById('prev').onclick=()=>go(k-1); document.getElementById('next').onclick=()=>go(k+1);
let x0=null; document.addEventListener('touchstart',e=>x0=e.touches[0].clientX); document.addEventListener('touchend',e=>{{if(x0==null)return;const d=e.changedTouches[0].clientX-x0;if(Math.abs(d)>40)go(k+(d<0?1:-1));x0=null}});
document.addEventListener('keydown',e=>{{if(e.key==='ArrowRight')go(k+1);if(e.key==='ArrowLeft')go(k-1)}});
go(k);
</script></body></html>"""
