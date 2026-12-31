// Phase C2 parity reference for cerebuild_clay_sdf_compiler.py (SDF eval only).
// Mirrors crates/axon-gfx/src/clay_sdf.rs formulas exactly.
function sminPoly(a,b,k){ if(k<=1e-5) return Math.min(a,b); const h=Math.max(k-Math.abs(a-b),0)/k; return Math.min(a,b)-h*h*k*0.25; }
function hash3(ix,iy,iz,seed){ let h=(ix*374761393+iy*668265263+iz*1274126177+seed*974634211)>>>0; h^=h>>>13; h=(Math.imul(h,1274126177))>>>0; h^=h>>>16; return (h&0xFFFF)/65535; }
function valueNoise(p,seed){ const [x,y,z]=p, ix=Math.floor(x),iy=Math.floor(y),iz=Math.floor(z), fx=x-ix,fy=y-iy,fz=z-iz;
 const sm=t=>t*t*(3-2*t); const c=(a,b,c)=>hash3(ix+a,iy+b,iz+c,seed);
 const x00=c(0,0,0)+(c(1,0,0)-c(0,0,0))*sm(fx), x10=c(0,1,0)+(c(1,1,0)-c(0,1,0))*sm(fx), x01=c(0,0,1)+(c(1,0,1)-c(0,0,1))*sm(fx), x11=c(0,1,1)+(c(1,1,1)-c(0,1,1))*sm(fx);
 const y0=x00+(x10-x00)*sm(fy), y1=x01+(x11-x01)*sm(fy); return y0+(y1-y0)*sm(fz); }
function evalSdf(node,p){
 switch(node.op){
  case 'sd.sphere': return Math.hypot(p[0]-node.center[0],p[1]-node.center[1],p[2]-node.center[2])-node.r;
  case 'sd.ellipsoid': { const q=p.map((v,i)=>(v-node.center[i])/node.radii[i]); const k0=Math.hypot(...q); const k1=Math.sqrt(q.reduce((s,v,i)=>s+(v*v/node.radii[i])**2,0)); return k1>1e-6? k0*(k0-1)+(k1-1)/k1 : k0-1; }
  case 'sd.capsule': { const ba=node.b.map((v,i)=>v-node.a[i]); const h=Math.max(0,Math.min(1, p.reduce((s,v,i)=>s+(v-node.a[i])*ba[i],0)/Math.max(ba.reduce((s,v)=>s+v*v,0),1e-12))); const cl=node.a.map((v,i)=>v+ba[i]*h); const r=node.ra+(node.rb-node.ra)*h; return Math.hypot(...p.map((v,i)=>v-cl[i]))-r; }
  case 'sd.box': { const q=p.map((v,i)=>Math.abs(v-node.center[i])-node.half_extents[i]); return Math.hypot(...q.map(v=>Math.max(v,0)))+Math.min(Math.max(...q),0)-node.r; }
  case 'sd.torus': { const q=p.map((v,i)=>v-node.center[i]); return Math.hypot(Math.hypot(q[0],q[2])-node.major_r,q[1])-node.minor_r; }
  case 'op.union': return Math.min(...node.children.map(c=>evalSdf(c,p)));
  case 'op.blend': return node.children.reduce((v,c,i)=> i? sminPoly(v,evalSdf(c,p),node.k):evalSdf(c,p));
  case 'op.carve': return -sminPoly(-evalSdf(node.a,p),evalSdf(node.b,p),node.k);
  case 'op.intersect': return Math.max(evalSdf(node.a,p),evalSdf(node.b,p));
  case 'op.translate': return evalSdf(node.child,p.map((v,i)=>v-node.offset[i]));
  case 'op.squash': { const sy=Math.min(Math.max(1+node.amount,0.55),1.65), sxz=1/Math.sqrt(sy); return evalSdf(node.child,[p[0]*sxz,node.y0+(p[1]-node.y0)*sy,p[2]*sxz])/Math.max(sy,sxz); }
  case 'op.handmade': return evalSdf(node.child,p)+node.amp*2*(valueNoise(p.map(v=>v*node.freq),node.seed)-0.5);
  default: throw new Error('unknown op '+node.op);
 }
}
module.exports={evalSdf,sminPoly};
if(require.main===module){ const [,,nodeJson,pJson]=process.argv; console.log(evalSdf(JSON.parse(nodeJson),JSON.parse(pJson))); }
