"""Self-contained interactive dashboard (docs/index.html): no server, no keys, no external libraries.

Precomputes, for each family of designs and each number of sites K, the open sites and the outcome under
nine named disruption scenarios (re-optimised allocation), then embeds it all as JSON in one HTML file.
"""
import json
import numpy as np
from .data import ROOT, build_instance
from .model import recourse, design_milp, fixed_cost
from .scenarios import normal, named_suite

KMIN, KMAX = 5, 22


def _pack(I, open_mask):
    o = recourse(I, open_mask, keep_flows=True)
    loads = np.asarray(o.flows.sum(0)).ravel()
    fx = fixed_cost(I, open_mask, loads)
    scen = {}
    for sc in named_suite(I, open_mask, loads):
        r = recourse(I, open_mask, sc, keep_flows=True)
        f = r.flows.toarray()
        dem = I.d * sc.dm
        assign = [int(f[i].argmax()) if f[i].sum() > 0.5 * dem[i] else (int(f[i].argmax()) if f[i].sum() > 0 else -1) for i in range(I.nz)]
        um = ''.join(str(min(9, int(round(9 * max(0.0, 1 - f[i].sum() / dem[i]))))) for i in range(I.nz))
        scen[sc.name] = dict(fill=round(r.fill, 4), ontime=round(r.ontime_share, 4), cost=round(r.var_cost), unmet=round(dem.sum() - r.served), assign=assign, um=um)
    return dict(open=[int(j) for j in np.where(open_mask)[0]], fixed=round(fx), scen=scen)


def build_data(I, designs, resilient_a_params, time_limit=60):
    fams = {'cost_optimal': {}, 'resilient_A': {}, 'resilient_B': {}}
    for K in range(KMIN, KMAX + 1):
        r = design_milp(I, [normal(I)], K=K, time_limit=time_limit, mip_gap=0.002)
        if r.status in ('optimal',) or r.status.startswith('limit'):
            fams['cost_optimal'][K] = _pack(I, r.open)
        R = resilient_a_params
        ra = design_milp(I, [normal(I)], K=K, headroom=R['headroom'],
                         dual_cover=dict(radius_km=R['cover_radius_km'], share=R['cover_share']), time_limit=time_limit, mip_gap=0.005)
        if ra.status == 'optimal' or ra.status.startswith('limit'):
            if ra.open.sum() == K: fams['resilient_A'][K] = _pack(I, ra.open)
        print('dashboard K', K, flush=True)
    kb = int(designs['resilient_B']['open'].sum())
    fams['resilient_B'][kb] = _pack(I, designs['resilient_B']['open'])
    z = I.zones
    return dict(zones=[[str(z.name[i]), round(float(z.lat[i]), 3), round(float(z.lon[i]), 3), round(float(I.d[i]))] for i in range(I.nz)],
                cand=[int(c) for c in I.cand], families=fams, D=round(I.D), C=round(I.C))


def write_html(data, out=None):
    out = out or ROOT / 'docs' / 'index.html'
    out.parent.mkdir(exist_ok=True)
    html = TEMPLATE.replace('__DATA__', json.dumps(data, separators=(',', ':')))
    out.write_text(html, encoding='utf-8')
    return out


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Network Resilience Lab dashboard</title>
<style>
:root{--bg:#fff;--fg:#1d2430;--mut:#667085;--card:#f5f7fa;--line:#d7dce3;--acc:#0072B2;--bad:#D55E00;--good:#009E73}
@media (prefers-color-scheme:dark){:root{--bg:#12161c;--fg:#e6e9ee;--mut:#98a2b3;--card:#1b212a;--line:#2d3642;--acc:#56B4E9;--bad:#ff8a4c;--good:#3ed3a3}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg)}
.wrap{max-width:1100px;margin:0 auto;padding:16px}h1{font-size:20px;margin:0 0 4px}.sub{color:var(--mut);margin-bottom:12px}
.ctl{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin-bottom:12px}
label{font-weight:600;display:block;margin-bottom:4px}select,input[type=range]{width:100%}
.grid{display:grid;grid-template-columns:2fr 1fr;gap:12px}@media(max-width:800px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}
.kpis{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}.kpi{border:1px solid var(--line);border-radius:8px;padding:8px;background:var(--bg)}
.kpi b{display:block;font-size:20px}.kpi span{color:var(--mut);font-size:12px}
svg{width:100%;height:auto;display:block}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:4px 6px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
.note{color:var(--mut);font-size:12px;margin-top:10px}.leg span{display:inline-block;margin-right:12px;font-size:12px}
</style></head><body><div class="wrap">
<h1>Network design and disruption resilience</h1>
<div class="sub">Simulation only. Synthetic demand on real US city locations (GeoNames). Assumed costs. Not a statement about any real network.</div>
<div class="ctl">
 <div><label>Number of sites: <span id="kv"></span></label><input id="k" type="range"></div>
 <div><label>Design</label><select id="fam"></select></div>
 <div><label>Disruption</label><select id="sc"></select></div>
</div>
<div class="grid">
 <div class="card"><svg id="map" viewBox="0 0 800 480"></svg>
  <div class="leg"><span>&#9632; open site</span><span>&#9679; demand zone, coloured by the site that serves most of it</span><span style="color:var(--bad)">&#9711; red ring: orders unserved</span></div></div>
 <div>
  <div class="card"><div class="kpis" id="kpis"></div></div>
  <div class="card" style="margin-top:12px"><b>Same K and disruption, all designs</b><table id="cmp"></table></div>
 </div>
</div>
<div class="card" style="margin-top:12px"><b>Normal-week cost against number of sites</b> (fixed + safety stock + transport/late/unmet; dot = selected K)<svg id="cost" viewBox="0 0 800 220"></svg></div>
<div class="note">Allocation after each disruption is re-optimised (LP). Resilient A = capacity headroom and dual coverage rules. Resilient B (scenario-based) exists only at its own optimal K. Where a design has no solution at a K, the controls say so. Methods and limits: README.md and METHODS.md.</div>
</div>
<script>
const DATA=__DATA__;
const FAMNAME={cost_optimal:'Cost-optimal',resilient_A:'Resilient A (headroom + dual cover)',resilient_B:'Resilient B (scenario-based)'};
const PAL=['#0072B2','#E69F00','#009E73','#CC79A7','#56B4E9','#D55E00','#7a5195','#8c564b','#17becf','#bcbd22','#e377c2','#2ca02c','#9467bd','#ff7f0e','#7f7f7f','#1f77b4','#aec7e8','#98df8a','#ffbb78','#c5b0d5','#f7b6d2','#dbdb8d'];
const $=id=>document.getElementById(id);
const fmt=(x,d=0)=>x.toLocaleString(undefined,{maximumFractionDigits:d});
const fams=Object.keys(DATA.families);
const allK=[...new Set(fams.flatMap(f=>Object.keys(DATA.families[f]).map(Number)))].sort((a,b)=>a-b);
$('k').min=allK[0];$('k').max=allK[allK.length-1];$('k').step=1;$('k').value=10;
$('fam').innerHTML=fams.map(f=>`<option value="${f}">${FAMNAME[f]}</option>`).join('');
const anyDesign=Object.values(DATA.families.cost_optimal)[0];
const scNames=Object.keys(anyDesign.scen);
$('sc').innerHTML=scNames.map(s=>`<option>${s}</option>`).join('');
const lons=DATA.zones.map(z=>z[2]),lats=DATA.zones.map(z=>z[1]);
const lo0=-125,lo1=-66,la0=24,la1=50,W=800,H=480,cl=Math.cos(37*Math.PI/180);
const sx=(lon)=>20+(lon-lo0)/(lo1-lo0)*(W-40), sy=(lat)=>H-20-(lat-la0)/(la1-la0)*(H-40);
function pick(f,k){const m=DATA.families[f];if(m[k])return m[k];return null}
function nearestK(f,k){const ks=Object.keys(DATA.families[f]).map(Number);if(!ks.length)return null;return ks.reduce((a,b)=>Math.abs(b-k)<Math.abs(a-k)?b:a)}
function draw(){
 let k=+$('k').value,f=$('fam').value,sc=$('sc').value;
 let d=pick(f,k),note='';
 if(!d){const kk=nearestK(f,k);d=pick(f,kk);note=`No ${FAMNAME[f]} design at K=${k}; showing K=${kk}.`;k=kk}
 $('kv').textContent=k+(note?'  ('+note+')':'');
 const r=d.scen[sc]||d.scen['normal'];
 let s='';
 DATA.zones.forEach((z,i)=>{const a=r.assign[i],col=a>=0?PAL[a%PAL.length]:'#999';const rad=2+Math.sqrt(z[3])/22;
  s+=`<circle cx="${sx(z[2])}" cy="${sy(z[1])}" r="${rad}" fill="${col}" fill-opacity=".55"><title>${z[0]}: ${fmt(z[3])} orders/wk</title></circle>`;
  const u=+r.um[i];if(u>=1)s+=`<circle cx="${sx(z[2])}" cy="${sy(z[1])}" r="${rad+2.5}" fill="none" stroke="var(--bad)" stroke-width="${0.6+u/3}"/>`});
 d.open.forEach(j=>{const z=DATA.zones[DATA.cand[j]];const col=PAL[j%PAL.length];
  s+=`<rect x="${sx(z[2])-6}" y="${sy(z[1])-6}" width="12" height="12" fill="${col}" stroke="var(--fg)" stroke-width="1.5"><title>${z[0]} site</title></rect>`});
 $('map').innerHTML=s;
 const fx=d.fixed,base=d.scen['normal'];
 $('kpis').innerHTML=[['Orders served',fmt(100*r.fill,1)+'%'],['On time',fmt(100*r.ontime,1)+'%'],['Orders unserved / wk',fmt(r.unmet)],
  ['Week cost, $M',fmt((fx+r.cost)/1e6,2)],['Normal-week cost, $M',fmt((fx+base.cost)/1e6,2)],['Open sites',d.open.length]].map(x=>`<div class="kpi"><b>${x[1]}</b><span>${x[0]}</span></div>`).join('');
 let t='<tr><th>Design</th><th>Fill</th><th>On time</th><th>Wk cost $M</th></tr>';
 fams.forEach(ff=>{const dd=pick(ff,k);if(!dd){t+=`<tr><td>${FAMNAME[ff]}</td><td colspan=3>no design at K=${k}</td></tr>`;return}
  const rr=dd.scen[sc];t+=`<tr><td>${FAMNAME[ff]}</td><td>${fmt(100*rr.fill,1)}%</td><td>${fmt(100*rr.ontime,1)}%</td><td>${fmt((dd.fixed+rr.cost)/1e6,2)}</td></tr>`});
 $('cmp').innerHTML=t;
 // cost curve
 const pts=Object.keys(DATA.families[f]).map(Number).sort((a,b)=>a-b).map(kk=>[kk,(DATA.families[f][kk].fixed+DATA.families[f][kk].scen.normal.cost)/1e6]);
 const all=fams.flatMap(ff=>Object.keys(DATA.families[ff]).map(kk=>(DATA.families[ff][kk].fixed+DATA.families[ff][kk].scen.normal.cost)/1e6));
 const ymin=Math.min(...all)*0.97,ymax=Math.max(...all)*1.02,kx=a=>40+(a-allK[0])/(allK[allK.length-1]-allK[0])*740,ky=v=>200-(v-ymin)/(ymax-ymin)*170;
 let c='';fams.forEach((ff,fi)=>{const p=Object.keys(DATA.families[ff]).map(Number).sort((a,b)=>a-b).map(kk=>[kk,(DATA.families[ff][kk].fixed+DATA.families[ff][kk].scen.normal.cost)/1e6]);
  const col=['#0072B2','#E69F00','#D55E00'][fi];
  if(p.length>1)c+=`<polyline fill="none" stroke="${col}" stroke-width="${ff===f?2.5:1.2}" points="${p.map(q=>kx(q[0])+','+ky(q[1])).join(' ')}"/>`;
  else p.forEach(q=>c+=`<circle cx="${kx(q[0])}" cy="${ky(q[1])}" r="5" fill="${col}"/>`);
  c+=`<text x="${44+fi*230}" y="14" fill="${col}" font-size="12">${FAMNAME[ff]}</text>`});
 const cur=pts.find(q=>q[0]===k);if(cur)c+=`<circle cx="${kx(k)}" cy="${ky(cur[1])}" r="6" fill="none" stroke="var(--fg)" stroke-width="2"/>`;
 allK.forEach(kk=>{if(kk%2===0)c+=`<text x="${kx(kk)}" y="216" font-size="10" text-anchor="middle" fill="var(--mut)">${kk}</text>`});
 c+=`<text x="4" y="${ky(ymin)}" font-size="10" fill="var(--mut)">$${ymin.toFixed(1)}M</text><text x="4" y="${ky(ymax)+10}" font-size="10" fill="var(--mut)">$${ymax.toFixed(1)}M</text>`;
 $('cost').innerHTML=c;
}
try{new URLSearchParams(location.hash.slice(1)).forEach((v,k)=>{if($(k))$(k).value=v})}catch(e){}  // optional deep link, e.g. #k=12&fam=resilient_A&sc=Demand%20surge%20%2B40%25
['k','fam','sc'].forEach(id=>$(id).addEventListener('input',draw));draw();
</script></body></html>
"""
