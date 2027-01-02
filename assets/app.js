'use strict';
const $ = id => document.getElementById(id);
const data = recallData;
const key = 'recallDB.practice.v1';
const day = () => Math.floor(Date.now()/86400000);
const pct = x => x < .0005 ? '<0.1%' : (100*x).toFixed(1)+'%';
const escapeHTML = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const dot = (weights, x) => x.reduce((v,f,i) => v+weights[i+1]*f,weights[0]);
let personal = [];
try {
  const saved = JSON.parse(localStorage.getItem(key));
  if (Array.isArray(saved)) personal=saved;
} catch {}
function save(){
  try {localStorage.setItem(key,JSON.stringify(personal))}
  catch {alert('Browser storage is unavailable. Changes will only last until this page closes.')}
}
function predict([id,solve,hints,confidence,success,failure,mastery,gap,minutes],custom){
  const difficulty = custom ? custom.difficulty : id%3+1;
  const x=[difficulty,solve,hints,confidence,success,failure,mastery];
  const half=2**Math.max(-10,Math.min(20,dot(data.hlr,x)));
  const recall=Math.min(1-1e-7,Math.max(1e-7,2**(-gap/half)));
  x.splice(4,0,gap);
  const lr=1/(1+Math.exp(-dot(data.lr,x)));
  return {id,name:custom ? custom.name : data.problems[id], topic:data.topics[custom ? custom.topic : Math.floor(id/4)],
    minutes,success,failure,gap,mastery,half,recall,lr,priority:(1-recall)*(2-mastery)/minutes};
}
function plan(rows,budget){
  const selected=[];
  for(const r of [...rows].sort((a,b)=>b.priority-a.priority || a.id-b.id)){
    if(r.minutes<=budget){selected.push(r);budget-=r.minutes}
  }
  return selected;
}
function myRows(){
  const counts=data.topics.map(()=>[1,2]);
  for(const p of personal){
    counts[p.topic][0]+=p.success;
    counts[p.topic][1]+=p.success+p.failure;
  }
  return personal.map((p,i)=>{
    const [s,n]=counts[p.topic];
    const minutes=Math.min(30,Math.max(5,p.solve%4===1?Math.floor(p.solve/2):Math.round(p.solve/2)));
    return predict([i,p.solve,p.hints,p.confidence,p.success,p.failure,s/n,Math.max(0,day()-p.last),minutes],p);
  });
}
function chart(r){
  $('subject').textContent=r?r.name:'No problem selected';
  $('chart').replaceChildren();
  $('insight').textContent='';
  if(!r)return;
  const end=Math.max(14,Math.ceil(r.gap/7)*7);
  const y=t=>12+100*(1-2**(-t/r.half));
  const path=Array.from({length:141},(_,i)=>(i?'L':'M')+(40+i*1.8)+' '+y(end*i/140)).join(' ');
  $('chart').innerHTML=`<svg viewBox="0 0 310 142" role="img" aria-label="Predicted recall declines to ${pct(r.recall)} after ${r.gap} days">
    <defs><linearGradient id="fade" x2="0" y2="1"><stop stop-color="#74e6cd" stop-opacity=".34"/><stop offset="1" stop-color="#74e6cd" stop-opacity="0"/></linearGradient></defs>
    <path d="M40 12H292M40 62H292M40 112H292" stroke="#35413f" stroke-dasharray="3 4"/>
    <g font-size="11" fill="#acb8b6"><text y="16">100%</text><text y="66">50%</text><text y="116">0%</text><text x="40" y="134">0d</text><text x="166" y="134" text-anchor="middle">${end/2}d</text><text x="292" y="134" text-anchor="end">${end}d</text></g>
    <path d="${path} L292 112H40Z" fill="url(#fade)"/><path d="${path}" fill="none" stroke="currentColor" stroke-width="2.5"/>
    <circle cx="${40+252*r.gap/end}" cy="${y(r.gap)}" r="4.5" fill="#101515" stroke="currentColor" stroke-width="2.5"/>
    </svg>`;
  $('insight').textContent='Estimated half-life of '+r.half.toFixed(1)+' days. The dot shows predicted recall '+r.gap+' days after the last attempt.';
}
let queue=[];
function render(){
  const student=+$('profile').value, budget=+$('budget').value;
  const rows=student?data.students[student-1].map(row=>predict(row)):myRows();
  queue=plan(rows,budget);
  const total=queue.reduce((s,r)=>s+r.minutes,0);
  $('personal').hidden=!!student;
  $('clear').disabled=!personal.length;
  $('minutes').textContent=budget+' min';
  document.querySelectorAll('.presets button').forEach(b=>{
    b.classList.toggle('active',+b.textContent===budget);
    b.setAttribute('aria-pressed',String(+b.textContent===budget));
  });
  $('count').textContent=queue.length+(queue.length===1?' problem':' problems');
  $('total').textContent=total+' of '+budget+' min';
  $('meter').innerHTML=queue.map(r=>'<i style="width:'+r.minutes*100/budget+'%"></i>').join('');
  $('download').disabled=!queue.length;
  $('list').replaceChildren();
  if(!queue.length)$('list').textContent=rows.length?'No problem fits. Increase the time budget.':'Log your first solved problem to build a queue.';
  const others=student?[]:rows.filter(r=>!queue.includes(r));
  [...queue,...others].forEach((r,i)=>{
    if(i===queue.length)$('list').insertAdjacentHTML('beforeend','<h3>Outside this budget</h3>');
    const item=document.createElement('details');
    item.innerHTML=`<summary><span class="num">${String(i+1).padStart(2,'0')}</span><span class="problem"><b>${escapeHTML(r.name)}</b><small>${r.topic}</small></span>
      <span class="risk">${escapeHTML(pct(r.recall))}<small>Recall</small></span><span class="duration">${r.minutes} min</span></summary>
      <div class="info"><p>Last attempt ${r.gap} days ago · ${r.success} recalled · ${r.failure} missed</p>
      <p>Topic mastery ${pct(r.mastery)} · HLR ${escapeHTML(pct(r.recall))} · Logistic Regression ${escapeHTML(pct(r.lr))}</p></div>`;
    item.ontoggle=()=>{if(item.open)chart(r)};
    if(!student){
      for(const [label,outcome] of [['Recalled',1],['Missed',0],['Remove',-1]]){
        const b=document.createElement('button');b.textContent=label;
        b.onclick=()=>{
          const p=personal[r.id];
          if(outcome<0){if(!confirm('Remove this problem and its history?'))return;personal.splice(r.id,1)}
          else {p[outcome?'success':'failure']++;p.last=day()}
          save();render();
        };
        item.lastElementChild.append(b,' ');
      }
    }
    $('list').append(item);
  });
  chart(queue[0]||others[0]);
  $('tip').textContent=student?'Simulated student · Day '+data.day+'. Expand a problem to compare predictions and view its curve.':'Expand a problem to record a review. Each result updates your queue.';
}
for(let i=1;i<=data.students.length;i++)$('profile').add(new Option('Student '+String(i).padStart(2,'0')+' · demo',i));
$('profile').value=personal.length?'0':'1';
$('profile').onchange=render;
$('budget').oninput=render;
document.querySelectorAll('.presets button').forEach(b=>b.onclick=()=>{$('budget').value=b.textContent;render()});
data.topics.forEach((t,i)=>$('topic').add(new Option(t,i)));
$('add').onclick=()=>$('dialog').showModal();
$('close').onclick=()=>$('dialog').close();
$('entry').onsubmit=e=>{
  e.preventDefault();
  personal.push({name:$('name').value.trim(),topic:+$('topic').value,difficulty:+$('difficulty').value,
    solve:+$('solve').value,hints:+$('hints').value,confidence:+$('confidence').value,
    last:day()-Number($('elapsed').value),success:0,failure:0});
  save();$('dialog').close();$('entry').reset();render();
};
$('clear').onclick=()=>{if(confirm('Delete all RecallDB practice history saved in this browser?')){personal=[];save();render()}};
$('download').onclick=()=>{
  const rows=queue.map((r,i)=>[i+1,r.name,r.topic,r.minutes+' min',pct(r.recall)+' estimated recall'].join(' · '));
  const text=['RecallDB — '+$('profile').selectedOptions[0].textContent,'Budget '+$('budget').value+' min. Trained on synthetic data.',...rows,$('total').textContent].join('\n');
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:'text/plain'}));a.download='RecallDB-plan.txt';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000);
};
let generation=0, searchTimer, ready=false;
function search(){
  const ticket=++generation;
  clearTimeout(searchTimer);
  const query=$('query').value.trim();
  const target=$('matches');
  if(!query){target.textContent='Enter a mistake to find similar notes.';return;}
  if(location.protocol==='file:'){
    target.textContent='Open the site through a local server to enable MiniLM. Run python serve.py from the project folder.';
    return;
  }
  target.textContent=ready?'Searching…':'Loading MiniLM for local search (about 34 MB on first use)…';
  searchTimer=setTimeout(async()=>{
    try {
      const {embed}=await import('./semantic.mjs');
      const q=await embed(query);
      ready=true;
      if(ticket!==generation)return;
      const hits=data.notes.map(([note,cluster,v])=>({note,cluster,
        score:Math.min(1,v.reduce((s,n,i)=>s+n*q[i],0))}))
        .filter(x=>x.score>0).sort((a,b)=>b.score-a.score).slice(0,5);
      target.innerHTML=hits.map(r=>`<div class="match flex"><span>${escapeHTML(r.note)}<small>K-Means cluster ${r.cluster+1}</small></span><span class="accent">${pct(r.score)} similarity</span></div>`).join('')||'No positive matches.';
    } catch(err) {
      if(ticket!==generation)return;
      console.error('MiniLM search failed',err);
      target.textContent='Search could not load. Check the model files and WebAssembly support, then try again.';
    }
  },220);
}
$('query').oninput=search;
$('scores').innerHTML=Object.values(data.metrics.models).map((r,i)=>`<tr><td>${['Constant baseline','Logistic Regression','Half-Life Regression'][i]}</td><td>${(r.accuracy*100).toFixed(2)}%</td><td>${r.log_loss.toFixed(4)}</td><td>${r.brier_score.toFixed(4)}</td><td>${r.roc_auc.toFixed(4)}</td></tr>`).join('');
function route(){
  const id=['models','mistakes'].includes(location.hash.slice(1))?location.hash.slice(1):'planner';
  document.querySelectorAll('main section').forEach(s=>s.hidden=s.id!==id);
  document.querySelectorAll('nav a').forEach(a=>a.hash==='#'+id?a.setAttribute('aria-current','page'):a.removeAttribute('aria-current'));
  if(id==='mistakes')search();
  window.scrollTo(0,0);
}
window.onhashchange=route;
render();route();
