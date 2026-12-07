"""Self-contained HTML for the offline Detail viewer."""

PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FlagPrism · Source-linked timeline</title>
<style>
:root{font:14px/1.5 system-ui,sans-serif;color:#151e2c;background:#eef1f6;--muted:#53647b;
  --border:#d7dfec;--blue:#2453a6;--accent:#325fc7;--wait:#a45d15;--work:#376bbd;--panel:#fff}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0}
header{display:flex;align-items:center;justify-content:space-between;gap:24px;background:#172536;color:#f6f9ff;padding:18px 25px}
h1{font-size:21px;margin:0}h2{font-size:15px;margin:0}h3{font-size:13px;margin:0}
small,.muted{color:var(--muted)}header small{color:#c0cee0}main{padding:18px 24px;max-width:1700px;margin:auto}
button,select,input{font:inherit}button,select{background:#fff;color:inherit;border:1px solid var(--border);border-radius:6px;padding:5px 10px}
button{cursor:pointer}button:hover{border-color:var(--accent)}button:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button[aria-pressed=true]{background:#e8efff;border-color:#6989cc;color:#182f65}button:disabled{opacity:.55;cursor:default}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:14px}
#capture{max-width:32ch}#status{margin-left:auto;font-size:12px;text-align:right}
.workspace{display:grid;grid-template-columns:minmax(275px,1fr) minmax(410px,2.1fr);gap:14px;align-items:start}
.panel{background:var(--panel);border:1px solid var(--border);border-radius:9px;min-width:0;overflow:hidden}
.panel-head{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:12px 14px;border-bottom:1px solid var(--border)}
#files{max-width:62%;min-width:0}#source-location{font-size:12px;overflow-wrap:anywhere;padding:8px 14px;background:#f8fafd}
#source-labels{display:flex;gap:10px;font:11px/1.7 system-ui,sans-serif;padding:1px 12px;color:var(--muted);border-bottom:1px solid var(--border)}
#source-list{background:#fdfdfe;overflow:auto;min-height:250px;max-height:540px}
.line{display:flex;width:100%;gap:10px;border:0;border-radius:0;background:none;text-align:left;
  font:12px/1.7 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;padding:0 12px}
.number{width:29px;text-align:right;color:#5e6a7c;flex:none}.count{width:34px;text-align:right;color:#2453a6;flex:none}
.line.has-events{color:#102650}.line.has-events:hover,.line.linked{background:#eff4ff}
.line[aria-pressed=true]{border:0;box-shadow:inset 3px 0 var(--accent)}
#source-empty{padding:14px}.controls{padding:10px 12px;display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.controls label{display:flex;align-items:center;gap:5px;font-size:12px}.controls input{max-width:100px}
.legend{display:flex;flex-wrap:wrap;gap:10px;border-top:1px solid var(--border);padding:8px 13px;color:var(--muted);font-size:11px}
.swatch{width:14px;height:10px;display:inline-block;vertical-align:middle;margin-right:3px;border-radius:2px}
.span-key{background:var(--work)}.wait-key{border:1px dashed var(--wait);background:#fff2db}.point-key{width:6px;border-left:2px solid #2e4066}
.gap,.gap-key{background:repeating-linear-gradient(135deg,#f1f4f9,#f1f4f9 4px,#e5ebf5 4px,#e5ebf5 5px)}
#tracks{max-height:440px;overflow:auto;padding:2px 12px 11px}
.track{display:grid;grid-template-columns:minmax(122px,27%) 1fr;align-items:center;gap:10px;padding:7px 1px;border-top:1px solid #e7ecf3}
.track:first-child{border-top:0}.track strong{font-size:12px;overflow-wrap:anywhere;display:block}.track small{font-size:11px;overflow-wrap:anywhere}
.lane{position:relative;min-height:26px;border:1px solid #e0e7f2;border-radius:3px;overflow:hidden}
.gap{position:absolute;top:0;bottom:0;pointer-events:none}
.ticks{display:flex;justify-content:space-between;color:var(--muted);font:10px ui-monospace,monospace;padding:4px 0 0}
.mark{position:absolute;border:none;padding:0;height:13px;top:6px;border-radius:2px;background:var(--work);z-index:1}
.mark.point,.mark.incomplete{height:15px;top:5px;width:9px!important;border:0;background:transparent;transform:translateX(-50%)}
.mark.point:after,.mark.incomplete:after{content:"";display:block;width:2px;height:100%;margin:auto;background:#293e66}
.mark.incomplete:after{border-left:2px dashed #ae5f43;background:none}
.mark.issue{background:#435677}
.mark.wait{border:1px dashed var(--wait);background:#ffe8bd}
.mark.producer{background:#237884}.mark.consumer{background:#7b54ba}
.legend .producer{background:#237884}.legend .consumer{background:#7b54ba}
#clock-warning{margin:0;padding:7px 12px;background:#fff3d9}
#pipeline-detail{margin:0 12px 8px}
.mark.group{border:1px solid #456298;background:transparent;color:#183965;font:10px ui-monospace,monospace;height:19px;top:3px;overflow:hidden;white-space:nowrap;text-align:center;min-width:3px}
.mark.group.match{background:#c6d7ff75}
.mark.selected{z-index:3;outline:2px solid #122b59;outline-offset:0;background:#a9c1ff}
.mark.match{z-index:2;outline:1px solid #244ba0;background:#8eb7ff}
.mark.dim{opacity:.2}.mark:hover,.mark:focus-visible{z-index:4;outline:2px solid #172e72}
#detail{min-height:90px;border-top:1px solid var(--border);padding:12px 14px;overflow-wrap:anywhere}
#detail p{margin:3px 0 8px}#detail dl{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;margin:6px 0}
#detail dt{color:var(--muted)}#detail dd{margin:0;font:12px/1.6 ui-monospace,monospace}
.link-list{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px}.link-list button{font:12px ui-monospace,monospace;text-align:left}
.event-family{border-top:1px solid var(--border);margin-top:6px;padding:5px 0}
.event-family summary{cursor:pointer;color:var(--blue);font-size:12px}
@media(max-width:760px){header{padding:12px}main{padding:12px}.workspace{grid-template-columns:1fr}#source-list{min-height:80px;max-height:220px}#status{margin-left:0}}
</style>
</head>
<body>
<header><div><h1>FlagPrism</h1><small>Source-linked timeline</small></div><small id="bundle"></small></header>
<main>
<div class="toolbar">
<label for="capture">Capture</label><select id="capture"></select>
<span id="status" class="muted" aria-live="polite"></span>
</div>
<div class="workspace">
<section class="panel" aria-labelledby="source-title">
<div class="panel-head"><h2 id="source-title">Captured source</h2><select id="files" aria-label="Source file"></select></div>
<div id="source-location" class="muted"></div>
<div id="source-labels"><span class="number">Line</span><span class="count">Events</span></div>
<div id="source-list"></div>
<p id="source-empty" class="muted" hidden>Source snapshot unavailable for this capture. Recorded locations are shown in event details.</p>
</section>
<section class="panel" aria-labelledby="timeline-title">
<div class="panel-head"><h2 id="timeline-title">Observers</h2><small id="axis-name">Independent local tick axes</small></div>
<p id="clock-warning" hidden></p>
<div class="controls">
<button id="execution-view" type="button" hidden>Execution</button>
<button id="pipeline-view" type="button" hidden>Pipeline</button>
<button id="overview" type="button" aria-pressed="false" title="Fold nearby marks and documented iterations. Select a group to expand it.">Overview</button>
<button id="raw" type="button" aria-pressed="true">Native events</button>
<button id="out" type="button" aria-label="Zoom out">−</button><button id="in" type="button" aria-label="Zoom in">+</button>
<label for="position">Pan <input id="position" type="range" min="0" max="1000" value="0"></label>
<button id="fit" type="button">Fit</button><button id="clear" type="button" disabled>Clear selection</button>
</div>
<div class="legend">
<span><i class="swatch span-key"></i>Measured interval</span>
<span><i class="swatch wait-key"></i>Wait bracket</span>
<span><i class="swatch point-key"></i>Issue / point</span>
<span><i class="swatch gap-key"></i>Unobserved</span>
<span id="group-key">×n Grouped events</span>
<span id="producer-key" hidden><i class="swatch producer"></i>Producer stage</span>
<span id="consumer-key" hidden><i class="swatch consumer"></i>Consumer stage</span>
</div>
<label id="pipeline-detail" hidden><input id="show-details" type="checkbox"> Show underlying role events</label>
<div id="tracks"></div>
<div id="detail" aria-live="polite"></div>
</section>
</div>
</main>
<script type="application/json" id="data">__TRACE__</script>
<script>
"use strict";
const data = JSON.parse(document.querySelector('#data').textContent);
const el = id => document.getElementById(id);
const node = (tag, text, className) => {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (className) n.className = className;
  return n;
};
const button = (text, action) => {
  const n = node('button',text); n.type = 'button'; n.addEventListener('click',action); return n;
};
const option = (value,label) => {
  const o = node('option',label); o.value=value; return o;
};
const fmt = value => Math.round(value).toLocaleString('en-US');
const shortFile = name => name.split('/').at(-1);
let capture, events, locations, file, selected, sourceLine, mode, span, pan, view;
const sameLine = (link, selection) => selection && link.source === selection.source && link.line === selection.line;
const observerProgram = observer => {
  const coords = observer.program ? 'program ['+observer.program.join(', ')+']' : 'program unavailable';
  return [coords,observer.local===null?'':'observer '+observer.local].filter(Boolean).join(' · ');
};
const observerKind = observer => observer.kind.split('.').filter(s=>s!=='scalar_observer').join(' · ').replaceAll('_',' ');
const observerLabel = observer => observer.label || (observerProgram(observer)+' · '+observerKind(observer));
const eventType = event => {
  if (event.kind === 'incomplete') return 'incomplete';
  if (event.kind === 'instant' || event.start === event.end) return 'point';
  if (event.semantic === 'wait_bracket') return 'wait';
  if (event.semantic === 'pipeline_stage') return event.pipeline_role.toLowerCase();
  return event.semantic === 'issue_interval' ? 'issue' : 'interval';
};
const describe = event => event.name+' · '+event.semantic.replaceAll('_',' ');
const isMatch = event => sourceLine && event.sources.some(link=>sameLine(link,sourceLine));
const extentFor = observer => capture.extent || observer.extent;
const windowFor = observer => [extentFor(observer)*pan,extentFor(observer)*(pan+span)];
function sourceKey(link){return link.source+'/'+link.line;}
function clearSelection(){
  selected = null; sourceLine = null; render();
}
function selectLine(link) {
  sourceLine = {source:link.source,line:link.line};
  selected = null; file = capture.sources.find(src=>src.id===link.source);
  const hits = locations.get(sourceKey(link)) || [];
  if (hits.length && !hits.some(({event,observer})=>{
    const [lo,hi]=windowFor(observer);return event.end>=lo && event.start<=hi;
  })) { span=1;pan=0; }
  render(true);
}
function selectEvent(item, jump=false) {
  selected=item; sourceLine=null;
  const link=item.event.sources.find(link=>link.source);
  if (link) file=capture.sources.find(src=>src.id===link.source);
  if (jump) {
    mode='native';
    const center=item.event.start/extentFor(item.observer);
    pan=Math.max(0,Math.min(1-span,center-span/2));
  }
  render(true);
  if (jump) [...el('tracks').querySelectorAll('.mark')].find(n=>n.dataset.event===item.event.id)?.focus({preventScroll:true});
}
function sourcePanel(scroll) {
  const top=el('source-list').scrollTop;
  el('source-list').replaceChildren();
  el('source-empty').hidden=Boolean(file);el('files').hidden=!file;
  el('source-location').hidden=!file;el('source-labels').hidden=!file;
  if (!file) return;
  el('files').value=file.id;
  el('source-location').textContent=file.file;
  el('source-location').title='Snapshot SHA-256 '+file.sha256+' · '+file.alignment.replaceAll('_',' ');
  const rows=document.createDocumentFragment();
  for (const [i,text] of file.lines.entries()) {
    const link={source:file.id,line:i+1};
    const count=(locations.get(sourceKey(link))||[]).length;
    const row=button('',()=>selectLine(link));row.className='line'+(count?' has-events':'');
    const active=sameLine(link,sourceLine);
    row.setAttribute('aria-pressed',String(active));
    if (selected?.event.sources.some(loc=>sameLine(loc,link))) row.classList.add('linked');
    row.setAttribute('aria-label','Line '+link.line+', '+count+' linked events: '+text);
    row.append(node('span',link.line,'number'),node('span',count||'', 'count'),node('span',text));
    rows.append(row);
  }
  el('source-list').append(rows);el('source-list').scrollTop=top;
  if (scroll) el('source-list').querySelector('.linked,[aria-pressed=true]')?.scrollIntoView({block:'nearest'});
}
function gaps(observer, lane, lo, hi) {
  let edge=0;
  const addGap=(a,b)=>{
    const start=Math.max(a,lo),end=Math.min(b,hi);
    if (end<=start) return;
    const gap=node('span',undefined,'gap');
    gap.style.left=100*(start-lo)/(hi-lo)+'%';gap.style.width=100*(end-start)/(hi-lo)+'%';
    lane.append(gap);
  };
  for (const event of observer.events) {
    if (event.start>edge) addGap(edge,event.start);
    edge=Math.max(edge,event.end);
  }
  addGap(edge,extentFor(observer));
}
function mark(lane, type, lo, hi, start, end, label, action, id, hit, chosen) {
  if (end<lo || start>hi) return;
  const item=button('',action);
  item.className='mark '+type+(chosen?' selected':hit?' match':sourceLine?' dim':'');
  item.title=label;item.setAttribute('aria-label',label);
  if (id) item.dataset.event=id;
  item.style.left=100*(Math.max(lo,start)-lo)/(hi-lo)+'%';
  item.style.width=100*(Math.min(hi,end)-Math.max(lo,start))/(hi-lo)+'%';
  if (type==='group') item.textContent=label.split(' · ')[0];
  lane.append(item);
}
function tracksPanel() {
  const top=el('tracks').scrollTop;
  const result=document.createDocumentFragment();
  const observers=view==='pipeline' ? capture.pipeline_observers : capture.observers;
  for (const observer of observers) {
    if (view==='pipeline' && observer.group && !el('show-details').checked) continue;
    const track=node('div',undefined,'track');
    const title=node('div');title.append(node('strong',observer.label || observerProgram(observer)),
      node('small',observerKind(observer)+' · '+observer.events.length+' events'+(observer.complete?'':' · incomplete')+(observer.dropped?' · '+observer.dropped+' dropped':'')));
    const region=node('div'), lane=node('div',undefined,'lane');
    const [lo,hi]=windowFor(observer);gaps(observer,lane,lo,hi);
    const groups=new Map();
    for (const event of observer.events) {
      const key=mode==='overview' && selected?.event.id!==event.id ?
        (event.iteration===null ? 'bin '+Math.floor(72*(event.start-lo)/(hi-lo)) : 'Iteration '+event.iteration) : event.id;
      if (!groups.has(key)) groups.set(key,[]);
      groups.get(key).push(event);
    }
    for (const [key,members] of groups) {
      if (members.length===1) {
        const event=members[0];
        const duration=event.duration===null ? '' : ' · '+event.duration+' ticks';
        mark(lane,eventType(event),lo,hi,event.start,event.end,describe(event)+duration,
            ()=>selectEvent({observer,event}),event.id,isMatch(event),selected?.event.id===event.id);
      } else {
        const start=members[0].start,end=members.reduce((hi,e)=>Math.max(hi,e.end),start);
        const caption=key.startsWith('Iteration')?key:'×'+members.length;
        mark(lane,'group',lo,hi,start,end,caption+' · '+members.length+' retained events. Select to expand.',
          ()=>{ span=Math.max(1/1024,Math.min(1,(end-start)/observer.extent*1.3));pan=Math.max(0,Math.min(1-span,start/observer.extent-span*.1));
                mode='native';render(); },null,members.some(isMatch),false);
      }
    }
    const unit=capture.unit || 'ticks';
    const axis=node('div',undefined,'ticks');axis.append(node('span',fmt(lo)+' '+unit),node('span',fmt(hi)+' '+unit));
    region.append(lane,axis);track.append(title,region); result.append(track);
  }
  el('tracks').replaceChildren(result);el('tracks').scrollTop=top;
}
function detailPanel() {
  const area=el('detail');area.replaceChildren();
  if (!selected) {
    if (sourceLine) {
      const matches=locations.get(sourceKey(sourceLine))||[];
      area.append(node('h3',shortFile(file.file)+':'+sourceLine.line+' · '+matches.length+' events'));
      if (matches.length) {
        const families=new Map();
        for (const item of matches) {
          const family=item.event.role || item.event.semantic;
          if (!families.has(family)) families.set(family,[]);
          families.get(family).push(item);
        }
        for (const [family,items] of families) {
          const section=node('details',undefined,'event-family');
          section.append(node('summary',family.replaceAll('_',' ')+' · '+items.length+' events'));
          const sites=new Map();
          for (const item of items) {
            const key=JSON.stringify([item.event.native,item.event.name,item.event.semantic]);
            if (!sites.has(key)) sites.set(key,[]);
            sites.get(key).push(item);
          }
          const list=node('div',undefined,'link-list');
          for (const visits of sites.values()) {
            const first=visits[0];
            const link=button(first.event.name+(visits.length===1?'':' ×'+visits.length),()=>selectEvent(first,true));
            link.title='Open first recorded occurrence · '+observerLabel(first.observer);
            list.append(link);
          }
          section.append(list);area.append(section);
        }
      }
    } else area.append(node('p','Select a source line or an event to inspect its linked records.','muted'));
    return;
  }
  const {event,observer}=selected;
  area.append(node('h3',event.name));
  const fields=node('dl');
  for (const [k,v] of [
    ['Semantic',event.semantic.replaceAll('_',' ')],['Native site',event.native],
    ['Compiler operations',event.operations.length?event.operations.join(', '):null],
    ['Observer',observerLabel(observer)],
    ['Physical identity',Object.keys(observer.physical).length?JSON.stringify(observer.physical):null],
    ['Recorded '+(event.kind==='incomplete'?'endpoint':'start'),event.tick+' local ticks'],
    ['Recorded span',event.duration===null?null:event.duration+' ticks'],
    ['Missing boundary',event.missing],
    ['Pipeline role',event.pipeline_role],['Role evidence',event.role_evidence],
    ['Compiler role',event.role],['Clock domain',observer.domain]
  ]) { if (v!==null && v!==undefined) fields.append(node('dt',k),node('dd',v)); }
  area.append(fields);
  const links=node('div',undefined,'link-list');
  for (const link of event.sources) {
    const label=shortFile(link.file)+':'+link.line+':'+link.column;
    const entry=link.source ? button(label,()=>selectLine(link)) : node('span',label+' (snapshot unavailable)','muted');
    entry.title=[link.file,link.role,link.provenance].filter(Boolean).map(s=>s.replaceAll('_',' ')).join(' · ');
    links.append(entry);
  }
  if (links.childNodes.length) area.append(links);
  if (event.boundary_events?.length) {
    const list=node('div',undefined,'link-list');
    for (const id of event.boundary_events) {
      const item=events.get(id);
      if (item) list.append(button(item.event.name,()=>{view='execution';selectEvent(item);}));
    }
    area.append(list);
  }
  const edges=capture.dependencies.filter(edge=>edge.source===event.id || edge.target===event.id);
  if (edges.length) {
    area.append(node('p','Verified capture dependencies','muted'));
    const list=node('div',undefined,'link-list');
    for (const edge of edges) {
      const upstream=edge.target===event.id;
      const item=events.get(upstream?edge.source:edge.target);
      if (item) list.append(button((upstream?'Upstream · ':'Downstream · ')+edge.label,()=>selectEvent(item,true)));
    }
    area.append(list);
  } else if (event.semantic==='wait_bracket') area.append(node('p','No verified dependency link was exported for this wait.','muted'));
}
function render(scroll=false) {
  el('execution-view').setAttribute('aria-pressed',String(view==='execution'));
  el('pipeline-view').setAttribute('aria-pressed',String(view==='pipeline'));
  for (const id of ['pipeline-detail','producer-key','consumer-key']) el(id).hidden=view!=='pipeline';
  el('overview').setAttribute('aria-pressed',String(mode==='overview'));
  el('raw').setAttribute('aria-pressed',String(mode==='native'));
  el('group-key').hidden=mode!=='overview';
  el('position').value=span===1?0:Math.round(1000*pan/(1-span));
  el('position').disabled=span===1;el('out').disabled=span===1;el('in').disabled=span<=1/1024;
  el('clear').disabled=!(selected||sourceLine);
  sourcePanel(scroll);tracksPanel();detailPanel();
}
function loadCapture(index) {
  capture=data.captures[index];events=new Map();locations=new Map();
  for (const observer of capture.observers) for (const event of observer.events) {
    const item={observer,event};events.set(event.id,item);
    const keys=new Set(event.sources.filter(link=>link.source).map(sourceKey));
    for (const key of keys) {
      if (!locations.has(key)) locations.set(key,[]);
      locations.get(key).push(item);
    }
  }
  file=capture.sources[0];selected=null;sourceLine=null;span=1;pan=0;
  view='execution';mode=capture.pipeline_observers?'native':'overview';
  el('execution-view').hidden=el('pipeline-view').hidden=!capture.pipeline_observers;
  el('overview').hidden=el('raw').hidden=Boolean(capture.pipeline_observers);
  el('clock-warning').hidden=!capture.limitation;
  el('clock-warning').textContent=capture.limitation || '';
  el('axis-name').textContent=capture.unit?capture.clock:'Independent local tick axes';
  el('files').replaceChildren(...capture.sources.map(s=>option(s.id,shortFile(s.file))));
  el('status').textContent=[capture.observers.length+' observers',events.size+' events',
    capture.complete?'Recorded stream complete':'Incomplete capture',capture.clock.replaceAll('_',' ')+' clock'].join(' · ');
  el('source-list').scrollTop=0;el('tracks').scrollTop=0;render();
  const firstLink=el('source-list').querySelector('.has-events');
  firstLink?.scrollIntoView({block:'nearest'});
}
function zoom(factor) {
  const middle=pan+span/2;
  span=Math.max(1/1024,Math.min(1,span*factor));pan=Math.max(0,Math.min(1-span,middle-span/2));
  if (factor<1) mode='native';render();
}
el('bundle').textContent=data.bundle;
el('capture').append(...data.captures.map((c,i)=>option(i,c.id)));
el('capture').addEventListener('change',()=>loadCapture(Number(el('capture').value)));
el('execution-view').onclick=()=>{view='execution';render();};
el('pipeline-view').onclick=()=>{view='pipeline';render();};
el('show-details').onchange=()=>tracksPanel();
el('files').addEventListener('change',()=>{file=capture.sources.find(s=>s.id===el('files').value);el('source-list').scrollTop=0;render();});
el('overview').onclick=()=>{mode='overview';render();};el('raw').onclick=()=>{mode='native';render();};
el('in').onclick=()=>zoom(.5);el('out').onclick=()=>zoom(2);el('fit').onclick=()=>{span=1;pan=0;render();};
el('position').oninput=()=>{pan=(1-span)*Number(el('position').value)/1000;tracksPanel();};
el('clear').onclick=clearSelection;
loadCapture(0);
</script>
</body>
</html>
'''
