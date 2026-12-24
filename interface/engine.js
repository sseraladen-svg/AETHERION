// The worlds and networks from aetherion/world.py, brain.py and memory_brain.py, ported to JavaScript.
const N = 6, MOVES = [[0,1],[0,-1],[1,0],[-1,0]], NAMES = ["right","left","down","up"];
const same = (a,b) => !!a && !!b && a[0]===b[0] && a[1]===b[1];
const inside = p => p[0]>=0 && p[0]<N && p[1]>=0 && p[1]<N;
const isWall = (w,p) => w.walls.some(q => same(q,p));
function move(w,pos,a,hasKey){
  const n=[pos[0]+MOVES[a][0], pos[1]+MOVES[a][1]];
  return (!inside(n) || isWall(w,n) || (same(n,w.door) && !hasKey)) ? pos : n;
}
function solve(w){ // shortest path length with full knowledge, or null
  const q=[[w.pos,w.hasKey,0]], seen=new Set([w.pos+"|"+w.hasKey]);
  for(let i=0;i<q.length;i++){const [p,h,d]=q[i];
    for(let a=0;a<4;a++){const n=move(w,p,a,h), k=h||same(n,w.key);
      if(same(n,w.goal)) return d+1;
      if(!seen.has(n+"|"+k)){seen.add(n+"|"+k); q.push([n,k,d+1]);}}}
  return null;
}
const rand = n => Math.floor(Math.random()*n);
function makeWorld(kind){
  for(;;){
    const cells=[]; for(let r=0;r<N;r++) for(let c=0;c<N;c++) cells.push([r,c]);
    const w={kind,walls:[],key:null,door:null,hasKey:false,steps:0};
    const take = list => list.splice(rand(list.length),1)[0];
    if(kind.includes("keydoor")){
      const wall=2+rand(N-3); w.door=[rand(N),wall];
      w.walls=cells.filter(p=>p[1]===wall && !same(p,w.door));
      const left=cells.filter(p=>p[1]<wall), right=cells.filter(p=>p[1]>wall);
      w.pos=take(left); w.key=take(left); w.goal=take(right);
    } else {
      w.walls=cells.filter(()=>Math.random()<0.2);
      const free=cells.filter(p=>!isWall(w,p)); w.pos=take(free); w.goal=take(free);
    }
    if(solve(w)!==null) return w;
  }
}
const copyWorld = w => JSON.parse(JSON.stringify(w));
function stepWorld(w,a,limit){
  w.steps++; w.pos=move(w,w.pos,a,w.hasKey);
  if(same(w.pos,w.key)) w.hasKey=true;
  if(same(w.pos,w.goal)) return {done:true,solved:true};
  if(w.kind.includes("moving") && w.steps%3===0){const n=move(w,w.goal,rand(4),false); if(!same(n,w.goal)) w.goal=n;}
  return {done:w.steps>=limit, solved:false};
}
// ---------- what each brain sees ----------
function fullView(w){
  const g=new Float32Array(6*N*N), set=(c,p)=>{g[c*N*N+p[0]*N+p[1]]=1;};
  set(0,w.pos); w.walls.forEach(p=>set(1,p)); set(2,w.goal);
  if(w.key && !w.hasKey) set(3,w.key);
  if(w.door) set(4,w.door);
  if(w.hasKey) g.fill(1,5*N*N);
  return g;
}
function partView(w,last){
  const o=new Float32Array(41);
  for(let i=0;i<3;i++) for(let j=0;j<3;j++){
    const p=[w.pos[0]+i-1,w.pos[1]+j-1], k=i*3+j;
    o[k]=(!inside(p)||isWall(w,p))?1:0;
    o[9+k]=same(p,w.goal)?1:0;
    o[18+k]=(same(p,w.key)&&!w.hasKey)?1:0;
    o[27+k]=same(p,w.door)?1:0;
  }
  o[36]=w.hasKey?1:0;
  if(last!==null) o[37+last]=1;
  return o;
}
// ---------- networks ----------
function decode(model){
  const out={};
  for(const [k,v] of Object.entries(model)){
    const bin=atob(v.data), bytes=new Uint8Array(bin.length);
    for(let i=0;i<bin.length;i++) bytes[i]=bin.charCodeAt(i);
    out[k]={shape:v.shape, d:new Float32Array(bytes.buffer)};
  }
  return out;
}
function linear(W,b,x){
  const [rows,cols]=W.shape, y=new Float32Array(rows);
  for(let r=0;r<rows;r++){let s=b?b.d[r]:0; for(let c=0;c<cols;c++) s+=W.d[r*cols+c]*x[c]; y[r]=s;}
  return y;
}
function conv(W,b,x){
  const [co,ci]=W.shape, y=new Float32Array(co*N*N);
  for(let o=0;o<co;o++) for(let r=0;r<N;r++) for(let c=0;c<N;c++){
    let s=b.d[o];
    for(let i=0;i<ci;i++) for(let dr=0;dr<3;dr++){const rr=r+dr-1; if(rr<0||rr>=N) continue;
      for(let dc=0;dc<3;dc++){const cc=c+dc-1; if(cc<0||cc>=N) continue;
        s+=W.d[((o*ci+i)*3+dr)*3+dc]*x[i*N*N+rr*N+cc];}}
    y[o*N*N+r*N+c]=s;
  }
  return y;
}
const relu = x => x.map(v=>v>0?v:0);
function softmax(x){const m=Math.max(...x), e=Array.from(x,v=>Math.exp(v-m)), s=e.reduce((a,b)=>a+b); return e.map(v=>v/s);}
function runBrain(m,obs){
  let h=relu(conv(m["see.0.weight"],m["see.0.bias"],obs));
  h=relu(conv(m["see.2.weight"],m["see.2.bias"],h));
  h=relu(conv(m["see.4.weight"],m["see.4.bias"],h));
  h=relu(linear(m["see.7.weight"],m["see.7.bias"],h));
  return {logits:linear(m["policy.weight"],m["policy.bias"],h), value:linear(m["value.weight"],m["value.bias"],h)[0], hidden:h,
    next: a => softmax(linear(m["predict.weight"],m["predict.bias"],[...h,...[0,1,2,3].map(i=>i===a?1:0)]))};
}
function runMemory(m,obs,prev,useMemory){
  const x=relu(linear(m["see.0.weight"],m["see.0.bias"],obs)), H=m["policy.weight"].shape[1];
  const h=useMemory?prev:new Float32Array(H);
  const i=linear(m["remember.weight_ih"],m["remember.bias_ih"],x), g=linear(m["remember.weight_hh"],m["remember.bias_hh"],h);
  const sig=v=>1/(1+Math.exp(-v)), out=new Float32Array(H);
  for(let k=0;k<H;k++){
    const r=sig(i[k]+g[k]), z=sig(i[H+k]+g[H+k]), n=Math.tanh(i[2*H+k]+r*g[2*H+k]);
    out[k]=(1-z)*n+z*h[k];
  }
  return {logits:linear(m["policy.weight"],m["policy.bias"],out), value:linear(m["value.weight"],m["value.bias"],out)[0], hidden:out};
}
function newMind(){return {last:null, hidden:new Float32Array(128)};}
function think(models,which,w,mind){
  if(which==="brain"){const obs=fullView(w), r=runBrain(models.brain,obs); return {...r,obs,probs:softmax(r.logits)};}
  const obs=partView(w,mind.last), r=runMemory(models[which],obs,mind.hidden,which==="memory");
  return {...r,obs,probs:softmax(r.logits)};
}
function choose(probs){let u=Math.random(); for(let a=0;a<4;a++){u-=probs[a]; if(u<=0) return a;} return 3;}
const limitFor = which => which==="brain"?40:60;
function episode(models,which,world,limit){
  const w=copyWorld(world), mind=newMind();
  for(;;){const t=think(models,which,w,mind), a=choose(t.probs); mind.last=a; mind.hidden=t.hidden;
    const r=stepWorld(w,a,limit||limitFor(which)); if(r.done) return {solved:r.solved,steps:w.steps};}
}
if(typeof module!=="undefined") module.exports={decode,runBrain,runMemory,fullView,partView,makeWorld,episode,solve,newMind};
