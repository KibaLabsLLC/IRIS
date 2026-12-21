// headspace_ui.h — the chat page with the 3D headspace view
//
// I.R.I.S. (Intelligent Reasoning Integration System) by Kiba Labs, LLC
//
// One page, two panes. The left pane is a WebGL view of the headspace: the
// island mesh comes from the server's Perlin heightmap, the markers are the
// reply tokens grounded at their homes, pins and the player. A click on the
// terrain moves the player or raises/lowers the land (POST /api/headspace);
// a click on a token label focuses that word for the next reply. The right
// pane is the chat. No external scripts or styles.
#ifndef IRIS_HEADSPACE_UI_H
#define IRIS_HEADSPACE_UI_H

namespace iris_ui {

inline const char* page() {
    return R"html(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>I.R.I.S</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:#fff;color:#000;height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{background:#fff;border-bottom:1px solid #e0e0e0;padding:12px 20px;display:flex;justify-content:space-between;align-items:center;gap:12px}
.logo{width:32px;height:32px;background:#000;border-radius:6px;display:flex;align-items:center;justify-content:center;font-weight:700;color:#fff;font-size:16px}
h1{font-size:18px;font-weight:600}
.left{display:flex;align-items:center;gap:12px}
.btn{padding:6px 14px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;font-size:13px;cursor:pointer;transition:all .2s}
.btn:hover{background:#f5f5f5}
main{flex:1;display:flex;min-height:0}
#worldPanel{width:44%;min-width:330px;border-right:1px solid #e0e0e0;display:flex;flex-direction:column;min-height:0}
#worldView{position:relative;flex:1;min-height:220px;background:#eef4f2;overflow:hidden}
#gl{position:absolute;inset:0;width:100%;height:100%;display:block;cursor:crosshair;touch-action:none}
#labels{position:absolute;inset:0;pointer-events:none;overflow:hidden}
.tok{position:absolute;transform:translate(-50%,-140%);pointer-events:auto;cursor:pointer;font-size:11px;font-weight:600;padding:2px 6px;border-radius:10px;background:rgba(255,255,255,.88);border:1px solid rgba(0,0,0,.14);color:#111;white-space:nowrap;box-shadow:0 1px 3px rgba(0,0,0,.12)}
.tok.pin{background:#111;color:#fff;border-color:#111}
.tok.focus{background:#0b6e5b;color:#fff;border-color:#0b6e5b}
.tok.first{outline:2px solid #0b6e5b}
#hud{position:absolute;left:12px;top:10px;font-size:11px;color:#38514b;background:rgba(255,255,255,.84);padding:6px 9px;border-radius:8px;border:1px solid rgba(0,0,0,.08);max-width:calc(100% - 24px);line-height:1.5}
#hud b{font-weight:600}
#controls{display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:8px 12px;border-bottom:1px solid #ececec;background:#fff}
.ctl{padding:5px 10px;font-size:12px;border:1px solid #dcdcdc;background:#fff;border-radius:6px;cursor:pointer}
.ctl:hover{background:#f5f5f5}
.ctl.active{background:#111;color:#fff;border-color:#111}
.hint{font-size:11px;color:#888;margin-left:auto}
#worldInfo{padding:8px 12px;font-size:12px;color:#444;line-height:1.8;border-bottom:1px solid #ececec;max-height:100px;overflow:auto}
.chip{display:inline-block;padding:1px 8px;margin:0 4px 2px 0;border-radius:10px;background:#f1f4f3;border:1px solid #dde5e2;cursor:pointer;font-size:11px}
.chip:hover{background:#e4ece9}
#chatPanel{flex:1;display:flex;flex-direction:column;min-width:0;min-height:0}
.messages{flex:1;overflow-y:auto;padding:20px;width:100%;max-width:820px;margin:0 auto}
.message{display:flex;gap:10px;margin-bottom:20px}
.avatar{width:28px;height:28px;border-radius:6px;display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:600;flex-shrink:0;border:1px solid #e0e0e0}
.message.user .avatar{background:#f5f5f5}
.message.ai .avatar{background:#000;color:#fff;border-color:#000}
.text{font-size:14px;line-height:1.6;padding:10px 14px;border-radius:8px;background:#fafafa;border:1px solid #e0e0e0}
.message.user .text{background:#f5f5f5}
.why{margin-top:8px;padding-top:6px;border-top:1px solid #ececec;font-size:11px;line-height:1.5;color:#555}
.why summary{cursor:pointer;color:#0b6e5b;font-weight:600;font-size:11px}
.why ol{margin:4px 0 0 16px;padding:0}
.why li{margin-bottom:2px}
.input-area{padding:16px 20px;background:#fff;border-top:1px solid #e0e0e0}
.wrapper{max-width:800px;margin:0 auto;display:flex;gap:10px}
textarea{flex:1;padding:10px 12px;border:1px solid #e0e0e0;border-radius:8px;font-size:14px;font-family:inherit;resize:none;background:#fafafa}
textarea:focus{outline:none;border-color:#000;background:#fff}
.send{padding:10px 20px;background:#000;color:#fff;border:none;border-radius:8px;font-size:14px;font-weight:600;cursor:pointer}
.send:hover{background:#1a1a1a}
.send:disabled{background:#e0e0e0;color:#999;cursor:not-allowed}
.typing{display:none;align-items:center;gap:6px;padding:10px 12px;color:#666;font-size:13px;margin-bottom:10px;background:#f5f5f5;border-radius:8px;width:fit-content}
.typing.active{display:flex}
.dot{width:4px;height:4px;border-radius:50%;background:#000;animation:t 1.4s ease-in-out infinite}
.dot:nth-child(1){animation-delay:0s}
.dot:nth-child(2){animation-delay:.2s}
.dot:nth-child(3){animation-delay:.4s}
@keyframes t{0%,60%,100%{opacity:.3}30%{opacity:1}}
.empty{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:16px}
.empty-icon{width:60px;height:60px;background:#000;border-radius:12px;display:flex;align-items:center;justify-content:center;font-size:28px;font-weight:700;color:#fff}
footer{padding:8px;text-align:center;font-size:12px;color:#999;border-top:1px solid #e0e0e0}
::-webkit-scrollbar{width:8px}
::-webkit-scrollbar-thumb{background:#e0e0e0;border-radius:4px}
@media (max-width:900px){
 body{height:auto;min-height:100vh;overflow:auto}
 main{flex-direction:column}
 #worldPanel{width:100%;min-width:0;height:52vh;border-right:none;border-bottom:1px solid #e0e0e0}
 #chatPanel{min-height:48vh}
}
</style>
</head>
<body>
<header>
<div class="left"><div class="logo">I</div><h1>I.R.I.S</h1></div>
<div class="left"><button class="btn" id="resetWorld">Reset world</button><button class="btn" onclick="clearChat()">Clear</button></div>
</header>
<main>
<section id="worldPanel">
  <div id="worldView">
    <canvas id="gl"></canvas>
    <div id="labels"></div>
    <div id="hud">Loading the headspace...</div>
  </div>
  <div id="controls">
    <button class="ctl active" id="mMove">Move</button>
    <button class="ctl" id="mUp">Raise land</button>
    <button class="ctl" id="mDown">Lower land</button>
    <span class="hint">Click terrain to use &middot; drag to orbit &middot; wheel to zoom &middot; click a token to focus it</span>
  </div>
  <div id="worldInfo"><span id="focusInfo">focus: &mdash;</span> &middot; <span id="nearbyInfo">nearby: &mdash;</span></div>
</section>
<section id="chatPanel">
  <div class="messages" id="msg"><div class="empty"><div class="empty-icon">I</div><div class="empty-text">I.R.I.S</div></div></div>
  <div class="input-area">
    <div class="typing" id="typ"><span>Thinking</span><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>
    <div class="wrapper"><textarea id="inp" placeholder="Message I.R.I.S..." rows="1"></textarea><button class="send" id="btn">Send</button></div>
  </div>
  <footer>I.R.I.S &middot; Intelligent Reasoning Integration System &middot; Kiba Labs, LLC</footer>
</section>
</main>
<script type="module">
// ── chat ────────────────────────────────────────────────────────────────
let h=[],s,f=1;
const i=document.getElementById('inp'),b=document.getElementById('btn'),g=document.getElementById('msg'),t=document.getElementById('typ');
i.addEventListener('input',function(){this.style.height='auto';this.style.height=Math.min(this.scrollHeight,120)+'px'});
async function send(){if(s)return;const v=i.value.trim();if(!v)return;s=1;if(f){g.innerHTML='';f=0}add('user',v);h.push({role:'user',text:v,time:Date.now()});i.value='';i.style.height='auto';t.classList.add('active');b.disabled=true;try{const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:v})});const d=await r.json();t.classList.remove('active');if(d.status==='ok'){const m=add('ai',d.response);h.push({role:'ai',text:d.response,time:Date.now()});save();if(d.headspace)applySnapshot(d.headspace);showWhy(m,d)}else{add('ai','Error: '+d.message)}}catch(e){t.classList.remove('active');add('ai','Connection error')}s=0;b.disabled=false;i.focus()}
function add(r,x){const d=document.createElement('div');d.className='message '+r;const a=document.createElement('div');a.className='avatar';a.textContent=r==='user'?'U':'I';const c=document.createElement('div');c.className='text';c.textContent=x;d.appendChild(a);d.appendChild(c);g.appendChild(d);g.scrollTop=g.scrollHeight;return d}
function showWhy(m,d){const w=document.createElement('div');w.className='why';const det=document.createElement('details');const sm=document.createElement('summary');sm.textContent='state & thought';det.appendChild(sm);if(d.self){const p=document.createElement('div');p.textContent='self: '+d.self;det.appendChild(p)}if(Array.isArray(d.thought)&&d.thought.length){const ol=document.createElement('ol');d.thought.forEach(t=>{const li=document.createElement('li');li.textContent=t.step+': '+t.note;ol.appendChild(li)});det.appendChild(ol)}w.appendChild(det);m.querySelector('.text').appendChild(w)}
function save(){try{localStorage.setItem('iris_history',JSON.stringify(h))}catch(e){}}
function load(){try{const d=localStorage.getItem('iris_history');if(d){h=JSON.parse(d);if(h.length>0){f=0;g.innerHTML='';h.forEach(m=>add(m.role,m.text))}}}catch(e){}}
window.clearChat=function(){if(confirm('Clear all messages?')){h=[];f=1;localStorage.removeItem('iris_history');g.innerHTML='<div class="empty"><div class="empty-icon">I</div><div class="empty-text">I.R.I.S</div></div>'}};
b.addEventListener('click',send);
i.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send()}});
load();i.focus();
window.addEventListener('beforeunload',()=>{save();navigator.sendBeacon('/api/save')});

// ── headspace: the 3D Perlin world ──────────────────────────────────────
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const cv=document.getElementById('gl'), labels=document.getElementById('labels'), hud=document.getElementById('hud');
const focusInfo=document.getElementById('focusInfo'), nearbyInfo=document.getElementById('nearbyInfo');
let snap=null, mode='move', gl=null, prog=null, mprog=null, terrainN=0, pointN=0, lineN=0;
let glRefs={}, labelItems=[], lastEye=[0,0,0], lastMvp=null, frame=0;
const cam={yaw:0.75,pitch:0.62,dist:44,tx:0,tz:0};

const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const norm=a=>{const l=Math.hypot(a[0],a[1],a[2])||1;return [a[0]/l,a[1]/l,a[2]/l];};
function lookAt(eye,center,up){
  const z=norm(sub(eye,center)), x=norm(cross(up,z)), y=cross(z,x);
  return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,eye),-dot(y,eye),-dot(z,eye),1]);
}
function perspective(fovy,aspect,near,far){
  const f=1/Math.tan(fovy/2), nf=1/(near-far);
  return new Float32Array([f/aspect,0,0,0,0,f,0,0,0,0,(far+near)*nf,-1,0,0,2*far*near*nf,0]);
}
function mul(a,b){
  const o=new Float32Array(16);
  for(let c=0;c<4;c++)for(let r=0;r<4;r++){let sum=0;for(let k=0;k<4;k++)sum+=a[k*4+r]*b[c*4+k];o[c*4+r]=sum;}
  return o;
}

function makeProg(vsSrc,fsSrc){
  const sh=(type,src)=>{const o=gl.createShader(type);gl.shaderSource(o,src);gl.compileShader(o);return o;};
  const p=gl.createProgram();
  gl.attachShader(p,sh(gl.VERTEX_SHADER,vsSrc));
  gl.attachShader(p,sh(gl.FRAGMENT_SHADER,fsSrc));
  gl.linkProgram(p);
  return p;
}
function initGL(){
  try{gl=cv.getContext('webgl',{antialias:true})||cv.getContext('experimental-webgl');}catch(e){gl=null;}
  if(!gl){hud.textContent='WebGL is not available in this browser. The chat and the world API still work.';return false;}
  const vs='attribute vec3 aPos; attribute vec3 aCol; uniform mat4 uMVP; uniform vec3 uEye; varying vec3 vCol; varying float vFog;'+
    'void main(){gl_Position=uMVP*vec4(aPos,1.0); float d=distance(aPos,uEye); vFog=clamp(1.0-d/130.0,0.0,1.0); vCol=aCol;}';
  const fs='precision mediump float; varying vec3 vCol; varying float vFog;'+
    'void main(){vec3 c=mix(vec3(0.93,0.95,0.94),vCol,vFog); gl_FragColor=vec4(c,1.0);}';
  prog=makeProg(vs,fs);
  const pvs='attribute vec3 aPos; attribute vec3 aCol; attribute float aSize; uniform mat4 uMVP; varying vec3 vCol;'+
    'void main(){gl_Position=uMVP*vec4(aPos,1.0); gl_PointSize=clamp(aSize*700.0/max(gl_Position.w,1.0),3.0,22.0); vCol=aCol;}';
  const pfs='precision mediump float; varying vec3 vCol;'+
    'void main(){vec2 d=gl_PointCoord-0.5; if(dot(d,d)>0.25) discard; gl_FragColor=vec4(vCol,1.0);}';
  mprog=makeProg(pvs,pfs);
  return true;
}

function sampleHeight(x,z){
  if(!snap)return 0;
  const G=snap.grid, sz=snap.size;
  let fx=(x/sz+0.5)*(G-1), fz=(z/sz+0.5)*(G-1);
  fx=Math.max(0,Math.min(G-1.001,fx)); fz=Math.max(0,Math.min(G-1.001,fz));
  const ix=Math.floor(fx), j=Math.floor(fz), u=fx-ix, v=fz-j;
  const H=(a,b2)=>snap.heights[b2*G+a];
  return (H(ix,j)*(1-u)+H(ix+1,j)*u)*(1-v)+(H(ix,j+1)*(1-u)+H(ix+1,j+1)*u)*v;
}

function buildTerrain(){
  const G=snap.grid, n=G*G, sz=snap.size, hs=snap.heights, lo=snap.min, hi=snap.max;
  const span=Math.max(1e-3,hi-lo), ds=sz/(G-1);
  const pos=new Float32Array(n*3), col=new Float32Array(n*3);
  const cA=[0.10,0.34,0.38], cB=[0.24,0.56,0.43], cC=[0.80,0.89,0.82];
  const H=(x,z)=>hs[Math.max(0,Math.min(G-1,z))*G+Math.max(0,Math.min(G-1,x))];
  for(let j=0;j<G;j++){
    for(let ix=0;ix<G;ix++){
      const k=j*G+ix;
      const x=(ix/(G-1)-0.5)*sz, z=(j/(G-1)-0.5)*sz, y=hs[k];
      pos[k*3]=x; pos[k*3+1]=y; pos[k*3+2]=z;
      const tt=Math.max(0,Math.min(1,(y-lo)/span));
      let c;
      if(tt<0.5){const u=tt*2;c=[cA[0]+(cB[0]-cA[0])*u,cA[1]+(cB[1]-cA[1])*u,cA[2]+(cB[2]-cA[2])*u];}
      else{const u=(tt-0.5)*2;c=[cB[0]+(cC[0]-cB[0])*u,cB[1]+(cC[1]-cB[1])*u,cB[2]+(cC[2]-cB[2])*u];}
      const nx=(H(ix-1,j)-H(ix+1,j))/(2*ds), nz=(H(ix,j-1)-H(ix,j+1))/(2*ds);
      const light=Math.max(0,(-nx*0.45+0.8-nz*0.35)/Math.sqrt(nx*nx+1+nz*nz));
      const sh=0.42+0.72*light;
      col[k*3]=Math.min(1,c[0]*sh); col[k*3+1]=Math.min(1,c[1]*sh); col[k*3+2]=Math.min(1,c[2]*sh);
    }
  }
  const idx=new Uint16Array((G-1)*(G-1)*6);
  let q=0;
  for(let j=0;j<G-1;j++)for(let ix=0;ix<G-1;ix++){
    const a=j*G+ix, b2=a+1, c2=a+G, d2=c2+1;
    idx[q++]=a; idx[q++]=c2; idx[q++]=b2; idx[q++]=b2; idx[q++]=c2; idx[q++]=d2;
  }
  terrainN=idx.length;
  const bind=(data,target)=>{const bf=gl.createBuffer();gl.bindBuffer(target,bf);gl.bufferData(target,data,gl.STATIC_DRAW);return bf;};
  glRefs.pos=bind(pos,gl.ARRAY_BUFFER);
  glRefs.col=bind(col,gl.ARRAY_BUFFER);
  glRefs.idx=bind(idx,gl.ELEMENT_ARRAY_BUFFER);
}

function buildMarkers(){
  if(!gl||!snap)return;
  const pts=[], line=[];
  const toks=snap.tokens||snap.trail||[];
  toks.forEach((tk,idx)=>{
    const focused=snap.focus&&tk.word===snap.focus;
    const c=focused?[0.04,0.56,0.45]:(idx===0?[0.05,0.05,0.05]:[0.10,0.62,0.50]);
    pts.push(tk.x,tk.y,tk.z,c[0],c[1],c[2],focused?1.35:1.0);
    line.push(tk.x,tk.ground+0.25,tk.z);
  });
  (snap.pins||[]).forEach(p=>{
    const hh=sampleHeight(p.x,p.z);
    pts.push(p.x,hh+1.5,p.z,0.85,0.62,0.10,1.25);
  });
  const ph=sampleHeight(snap.player.x,snap.player.z);
  pts.push(snap.player.x,ph+1.2,snap.player.z,0.05,0.05,0.05,1.2);
  pointN=pts.length/7;
  const bind=(arr)=>{const bf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,bf);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(arr),gl.STATIC_DRAW);return bf;};
  glRefs.points=bind(pts);
  lineN=line.length/3;
  glRefs.line=bind(line);

  // HTML labels for the grounded tokens and the pins.
  labels.innerHTML='';
  labelItems=[];
  const seen=new Set();
  toks.forEach((tk,idx)=>{
    const key=tk.word+'|'+tk.x.toFixed(1)+'|'+tk.z.toFixed(1);
    if(seen.has(key))return;
    seen.add(key);
    const el=document.createElement('span');
    el.className='tok'+(idx===0?' first':'')+(snap.focus===tk.word?' focus':'');
    el.textContent=tk.word;
    el.addEventListener('click',ev=>{ev.stopPropagation();setFocus(tk.word);});
    labels.appendChild(el);
    labelItems.push({el,x:tk.x,y:tk.y+0.45,z:tk.z});
  });
  (snap.pins||[]).forEach(p=>{
    const el=document.createElement('span');
    el.className='tok pin'+(snap.focus===p.word?' focus':'');
    el.textContent=p.word;
    el.addEventListener('click',ev=>{ev.stopPropagation();setFocus(p.word);});
    labels.appendChild(el);
    labelItems.push({el,x:p.x,y:sampleHeight(p.x,p.z)+1.9,z:p.z});
  });
}

function placeLabels(mvp,w,hh){
  for(const it of labelItems){
    const cx=mvp[0]*it.x+mvp[4]*it.y+mvp[8]*it.z+mvp[12];
    const cy=mvp[1]*it.x+mvp[5]*it.y+mvp[9]*it.z+mvp[13];
    const cw=mvp[3]*it.x+mvp[7]*it.y+mvp[11]*it.z+mvp[15];
    if(cw<=0.1){it.el.style.display='none';continue;}
    const sx=(cx/cw*0.5+0.5)*w, sy=(1-(cy/cw*0.5+0.5))*hh;
    if(sx<-60||sx>w+60||sy<-30||sy>hh+30){it.el.style.display='none';continue;}
    it.el.style.display='block';
    it.el.style.left=sx.toFixed(1)+'px';
    it.el.style.top=sy.toFixed(1)+'px';
  }
}

function drawFrame(){
  requestAnimationFrame(drawFrame);
  if(!gl||!snap||!prog||!glRefs.pos)return;
  const w=cv.clientWidth||1, hh=cv.clientHeight||1;
  if(cv.width!==w||cv.height!==hh){cv.width=w;cv.height=hh;}
  gl.viewport(0,0,w,hh);
  gl.clearColor(0.93,0.96,0.95,1);
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  const aspect=w/hh, fovy=Math.PI/180*50;
  const gy=sampleHeight(cam.tx,cam.tz)+0.7;
  const eye=[cam.tx+Math.cos(cam.pitch)*Math.sin(cam.yaw)*cam.dist, gy+Math.sin(cam.pitch)*cam.dist, cam.tz+Math.cos(cam.pitch)*Math.cos(cam.yaw)*cam.dist];
  const target=[cam.tx,gy-0.1,cam.tz];
  const view=lookAt(eye,target,[0,1,0]);
  const proj=perspective(fovy,aspect,0.5,320);
  const mvp=mul(proj,view);
  lastEye=eye; lastMvp=mvp;

  gl.useProgram(prog);
  gl.uniformMatrix4fv(gl.getUniformLocation(prog,'uMVP'),false,mvp);
  gl.uniform3fv(gl.getUniformLocation(prog,'uEye'),new Float32Array(eye));
  gl.bindBuffer(gl.ARRAY_BUFFER,glRefs.pos);
  let loc=gl.getAttribLocation(prog,'aPos'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc,3,gl.FLOAT,false,0,0);
  gl.bindBuffer(gl.ARRAY_BUFFER,glRefs.col);
  loc=gl.getAttribLocation(prog,'aCol'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc,3,gl.FLOAT,false,0,0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,glRefs.idx);
  gl.drawElements(gl.TRIANGLES,terrainN,gl.UNSIGNED_SHORT,0);

  if(lineN>1&&glRefs.line){
    gl.useProgram(prog);
    gl.uniformMatrix4fv(gl.getUniformLocation(prog,'uMVP'),false,mvp);
    gl.uniform3fv(gl.getUniformLocation(prog,'uEye'),new Float32Array(eye));
    gl.bindBuffer(gl.ARRAY_BUFFER,glRefs.line);
    const lp=gl.getAttribLocation(prog,'aPos'); gl.enableVertexAttribArray(lp); gl.vertexAttribPointer(lp,3,gl.FLOAT,false,0,0);
    const lc=gl.getAttribLocation(prog,'aCol'); gl.disableVertexAttribArray(lc); gl.vertexAttrib3f(lc,0.03,0.22,0.20);
    gl.drawArrays(gl.LINE_STRIP,0,lineN);
  }

  if(pointN>0&&glRefs.points&&mprog){
    gl.useProgram(mprog);
    gl.uniformMatrix4fv(gl.getUniformLocation(mprog,'uMVP'),false,mvp);
    gl.bindBuffer(gl.ARRAY_BUFFER,glRefs.points);
    const pp=gl.getAttribLocation(mprog,'aPos'); gl.enableVertexAttribArray(pp); gl.vertexAttribPointer(pp,3,gl.FLOAT,false,28,0);
    const pc=gl.getAttribLocation(mprog,'aCol'); gl.enableVertexAttribArray(pc); gl.vertexAttribPointer(pc,3,gl.FLOAT,false,28,12);
    const ps=gl.getAttribLocation(mprog,'aSize'); gl.enableVertexAttribArray(ps); gl.vertexAttribPointer(ps,1,gl.FLOAT,false,28,24);
    gl.drawArrays(gl.POINTS,0,pointN);
  }
  if((frame++%2)===0)placeLabels(mvp,w,hh);
}

function updateInfo(){
  if(!snap)return;
  const fw=snap.focus||'';
  focusInfo.innerHTML='focus: '+(fw?'<span class="chip" data-word="'+esc(fw)+'">'+esc(fw)+'</span>':'&mdash;');
  const nb=(snap.nearby||[]).slice(0,6).map(n=>'<span class="chip" data-word="'+esc(n.word)+'">'+esc(n.word)+' '+Number(n.distance).toFixed(1)+'</span>').join('');
  nearbyInfo.innerHTML='nearby: '+(nb||'&mdash;');
  document.querySelectorAll('#worldInfo .chip').forEach(ch=>{
    ch.addEventListener('click',()=>{const wd=ch.dataset.word;if(wd)setFocus(wd);});
  });
  const toks=(snap.tokens||[]).length;
  hud.innerHTML='<b>Headspace</b> &middot; Perlin island '+(snap.size|0)+'&times;'+(snap.size|0)+' &middot; player ('+Number(snap.player.x).toFixed(1)+', '+Number(snap.player.z).toFixed(1)+')<br>'+
    'reply tokens grounded: '+toks+' &middot; pins '+snap.pins.length+' &middot; edits '+snap.edits.length+' &middot; focus '+(fw?'<b>'+esc(fw)+'</b>':'&mdash;');
}

function applySnapshot(next){
  snap=next;
  if(!snap)return;
  cam.tx=snap.player.x; cam.tz=snap.player.z;
  if(gl){
    buildTerrain();
    buildMarkers();
  }
  updateInfo();
}

async function postWorld(payload){
  try{
    const r=await fetch('/api/headspace',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const d=await r.json();
    if(d&&d.heights)applySnapshot(d);
  }catch(e){}
}
function setFocus(word){
  const cur=snap&&snap.focus?snap.focus:'';
  postWorld({action:'focus',word:word===cur?'':word});
}
window.setFocus=setFocus;
window.resetWorld=()=>postWorld({action:'reset'});
document.getElementById('resetWorld').addEventListener('click',()=>postWorld({action:'reset'}));

function clickTerrain(e){
  if(!snap||!lastMvp)return;
  const r=cv.getBoundingClientRect(), w=r.width, hh=r.height;
  if(w<2||hh<2)return;
  const nx=((e.clientX-r.left)/w)*2-1, ny=1-((e.clientY-r.top)/hh)*2;
  const eye=lastEye;
  const gy=sampleHeight(cam.tx,cam.tz)+0.6;
  const fwd=norm([cam.tx-eye[0],gy-eye[1],cam.tz-eye[2]]);
  const right=norm(cross(fwd,[0,1,0]));
  const up=cross(right,fwd);
  const tan=Math.tan(Math.PI/180*25), aspect=w/hh;
  const dir=norm([fwd[0]+right[0]*nx*tan*aspect+up[0]*ny*tan,fwd[1]+right[1]*nx*tan*aspect+up[1]*ny*tan,fwd[2]+right[2]*nx*tan*aspect+up[2]*ny*tan]);
  let hit=null;
  for(let tt=1;tt<260;tt+=0.5){
    const px=eye[0]+dir[0]*tt, py=eye[1]+dir[1]*tt, pz=eye[2]+dir[2]*tt;
    if(Math.abs(px)>snap.size*0.5+2||Math.abs(pz)>snap.size*0.5+2)continue;
    if(py<sampleHeight(px,pz)){
      hit=[eye[0]+dir[0]*(tt-0.25),eye[1]+dir[1]*(tt-0.25),eye[2]+dir[2]*(tt-0.25)];
      break;
    }
  }
  if(!hit)return;
  const lim=snap.size*0.5-1.5;
  const x=Math.max(-lim,Math.min(lim,hit[0])), z=Math.max(-lim,Math.min(lim,hit[2]));
  if(mode==='move')postWorld({action:'move',x,z});
  else if(mode==='up')postWorld({action:'terraform',x,z,radius:3.2,delta:1.6});
  else postWorld({action:'terraform',x,z,radius:3.2,delta:-1.6});
}

let drag=null;
cv.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,moved:false,yaw:cam.yaw,pitch:cam.pitch};try{cv.setPointerCapture(e.pointerId);}catch(err){}});
cv.addEventListener('pointermove',e=>{
  if(!drag)return;
  const dx=e.clientX-drag.x, dy=e.clientY-drag.y;
  if(Math.abs(dx)+Math.abs(dy)>5)drag.moved=true;
  if(drag.moved){
    cam.yaw=drag.yaw-dx*0.006;
    cam.pitch=Math.max(0.12,Math.min(1.35,drag.pitch+dy*0.005));
  }
});
cv.addEventListener('pointerup',e=>{
  if(!drag)return;
  const wasDrag=drag.moved; drag=null;
  if(!wasDrag)clickTerrain(e);
});
cv.addEventListener('wheel',e=>{e.preventDefault();cam.dist=Math.max(10,Math.min(90,cam.dist*(1+Math.sign(e.deltaY)*0.08)));},{passive:false});

function setMode(m,btn){
  mode=m;
  document.querySelectorAll('.ctl').forEach(x=>x.classList.remove('active'));
  btn.classList.add('active');
}
document.getElementById('mMove').addEventListener('click',e=>setMode('move',e.target));
document.getElementById('mUp').addEventListener('click',e=>setMode('up',e.target));
document.getElementById('mDown').addEventListener('click',e=>setMode('down',e.target));

const usingGL=initGL();
async function fetchWorld(){
  try{const r=await fetch('/api/headspace');const d=await r.json();if(d&&d.heights)applySnapshot(d);}catch(e){}
}
fetchWorld().then(()=>{if(usingGL)requestAnimationFrame(drawFrame);});
</script>
</body>
</html>)html";
}

}  // namespace iris_ui

#endif  // IRIS_HEADSPACE_UI_H
