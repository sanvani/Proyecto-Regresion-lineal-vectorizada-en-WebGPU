"use strict";var LinRegBench=(()=>{var L=Object.defineProperty;var me=Object.getOwnPropertyDescriptor;var fe=Object.getOwnPropertyNames;var pe=Object.prototype.hasOwnProperty;var he=(a,e)=>{for(var r in e)L(a,r,{get:e[r],enumerable:!0})},de=(a,e,r,t)=>{if(e&&typeof e=="object"||typeof e=="function")for(let s of fe(e))!pe.call(a,s)&&s!==r&&L(a,s,{get:()=>e[s],enumerable:!(t=me(e,s))||t.enumerable});return a};var be=a=>de(L({},"__esModule",{value:!0}),a);var ze={};he(ze,{dropCache:()=>Ce,environmentInfo:()=>je,loadCalifornia:()=>oe,loadCovertype:()=>ie,registerDataset:()=>T,runCase:()=>Fe,verify:()=>Ee});var H=`struct Params {
  n: u32,
  p: u32,
  col0: u32,
  ncols: u32,
  num_chunks: u32,
  chunk_rows: u32,
  first_block: u32,
  _pad: u32,
  alpha_over_m: f32,
  inv_m: f32,
  _pad2: f32,
  _pad3: f32,
}
@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> xt: array<f32>;
@group(0) @binding(2) var<storage, read> y: array<f32>;
@group(0) @binding(3) var<storage, read> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> r: array<f32>;
const WG: u32 = 256u;
const MAX_COLS: u32 = 512u;
var<workgroup> th: array<f32, MAX_COLS>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  for (var j = li; j < prm.ncols; j += WG) {
    th[j] = theta[prm.col0 + j];
  }
  workgroupBarrier();
  let i = gid.x;
  if (i < prm.n) {
    var acc: f32 = 0.0;
    if (prm.first_block == 0u) {
      acc = r[i];
    } else {
      acc = -y[i];
    }
    for (var j = 0u; j < prm.ncols; j++) {
      acc += xt[j * prm.n + i] * th[j];
    }
    r[i] = acc;
  }
}`;var Y=`struct Params {
  n: u32, p: u32, col0: u32, ncols: u32,
  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,
  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,
}
@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> xt: array<f32>;
@group(0) @binding(2) var<storage, read> r: array<f32>;
@group(0) @binding(3) var<storage, read_write> partial: array<f32>;
const WG: u32 = 256u;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  let c = wid.x;
  let jl = wid.y;
  let start = c * prm.chunk_rows;
  let end = min(start + prm.chunk_rows, prm.n);
  let base = jl * prm.n;
  var acc: f32 = 0.0;
  for (var i = start + li; i < end; i += WG) {
    acc += xt[base + i] * r[i];
  }
  sh[li] = acc;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (li < s) {
      sh[li] += sh[li + s];
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    partial[(prm.col0 + jl) * prm.num_chunks + c] = sh[0];
  }
}`;var X=`struct Params {
  n: u32, p: u32, col0: u32, ncols: u32,
  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,
  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,
}
@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> partial: array<f32>;
@group(0) @binding(2) var<storage, read_write> theta: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j < prm.p) {
    var g: f32 = 0.0;
    for (var c = 0u; c < prm.num_chunks; c++) {
      g += partial[j * prm.num_chunks + c];
    }
    theta[j] = theta[j] - prm.alpha_over_m * g;
  }
}`;var $=`struct Params {
  n: u32, p: u32, col0: u32, ncols: u32,
  num_chunks: u32, chunk_rows: u32, first_block: u32, slot_offset: u32,
  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,
}
@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> r: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
const WG: u32 = 256u;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
  let c = wid.x;
  let start = c * prm.chunk_rows;
  let end = min(start + prm.chunk_rows, prm.n);
  var acc: f32 = 0.0;
  for (var i = start + li; i < end; i += WG) {
    let v = r[i];
    acc += v * v;
  }
  sh[li] = acc;
  workgroupBarrier();
  for (var s = WG / 2u; s > 0u; s = s >> 1u) {
    if (li < s) { sh[li] += sh[li + s]; }
    workgroupBarrier();
  }
  if (li == 0u) { out[prm.slot_offset + c] = sh[0]; }
}`;var V=`struct Params {
  n: u32, p: u32, col0: u32, ncols: u32,
  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,
  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,
}
@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> y: array<f32>;
@group(0) @binding(3) var<storage, read> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> r: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < prm.n) {
    var acc: f32 = 0.0;
    for (var j = 0u; j < prm.p; j++) {
      acc += x[i * prm.p + j] * theta[j];
    }
    r[i] = acc - y[i];
  }
}`;var Q=`struct Params {
  n: u32, p: u32, col0: u32, ncols: u32,
  num_chunks: u32, chunk_rows: u32, first_block: u32, _pad: u32,
  alpha_over_m: f32, inv_m: f32, _pad2: f32, _pad3: f32,
}
@group(0) @binding(0) var<uniform> prm: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> r: array<f32>;
@group(0) @binding(3) var<storage, read_write> theta: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = gid.x;
  if (j < prm.p) {
    var g: f32 = 0.0;
    for (var i = 0u; i < prm.n; i++) {
      g += x[i * prm.p + j] * r[i];
    }
    theta[j] = theta[j] - prm.alpha_over_m * g;
  }
}`;var J=256,K=512,Z=4096;function A(){return performance.now()}var j=class a{variant;device;adapterInfo;limits;timings={deviceInitMs:0,compileMs:0,uploadMs:0};hasTimestamps;pipes={};n=0;p=0;blocks=[];bufY;bufR;bufTheta;bufPartial;bufLoss;uniUpdate;bgUpdate;bgSumsqFinal;bgSumsq=[];uniSumsq=[];numChunks=1;chunkRows=1;ybar=0;sst=0;lastLayout="col";constructor(e,r,t,s,n){this.device=e,this.variant=r,this.adapterInfo=t,this.limits=s,this.hasTimestamps=n}static async create(e={}){let r=e.variant??"optimized";if(!("gpu"in navigator))throw new Error("WebGPU is not available in this browser");let t=A(),s=await navigator.gpu.requestAdapter({powerPreference:"high-performance"});if(!s)throw new Error("No WebGPU adapter found");let n=(e.gpuTimestamps??!0)&&s.features.has("timestamp-query"),i=await s.requestDevice({requiredFeatures:n?["timestamp-query"]:[],requiredLimits:{maxStorageBufferBindingSize:s.limits.maxStorageBufferBindingSize,maxBufferSize:s.limits.maxBufferSize}}),o=s.info,m=new a(i,r,{vendor:o.vendor,architecture:o.architecture,device:o.device,description:o.description,isFallback:o.isFallbackAdapter??!1},{maxStorageBufferBindingSize:i.limits.maxStorageBufferBindingSize,maxBufferSize:i.limits.maxBufferSize},n);m.timings.deviceInitMs=A()-t,i.lost.then(c=>{c.reason!=="destroyed"&&console.error("WebGPU device lost:",c.reason,c.message)}),e.maxBindingBytes&&(m.limits.maxStorageBufferBindingSize=Math.min(m.limits.maxStorageBufferBindingSize,e.maxBindingBytes));let f=A();return await m.compile(),m.timings.compileMs=A()-f,m}async compile(){let e=this.device,r=(s,n)=>e.createComputePipelineAsync({layout:"auto",compute:{module:e.createShaderModule({code:n,label:s}),entryPoint:"main"}}).then(i=>{this.pipes[s]=i}),t=[r("sumsq",$)];this.variant==="optimized"?t.push(r("residual",H),r("gradient",Y),r("update",X)):t.push(r("residual",V),r("gradient",Q)),await Promise.all(t)}colsPerBlock(e){return Math.max(1,Math.floor(this.limits.maxStorageBufferBindingSize/(4*e)))}async setData(e,r,t,s){if(e.length!==t*s||r.length!==t)throw new Error("bad dimensions");if(s>K)throw new Error(`p=${s} exceeds MAX_COLS=${K}`);if(Math.ceil(t/J)>65535)throw new Error("n too large for a 1-D dispatch");this.disposeData();let n=this.device,i=A();this.n=t,this.p=s,this.numChunks=Math.min(256,Math.max(1,Math.ceil(t/4096))),this.chunkRows=Math.ceil(t/this.numChunks);let o=GPUBufferUsage.STORAGE,m=GPUBufferUsage.COPY_DST,f=GPUBufferUsage.COPY_SRC,c=GPUBufferUsage.UNIFORM,h=(l,u,d)=>{let v=n.createBuffer({size:Math.ceil(l.byteLength/4)*4,usage:u,mappedAtCreation:!0,label:d});return new Float32Array(v.getMappedRange()).set(l),v.unmap(),v};this.bufY=h(r,o|m,"y"),this.bufR=n.createBuffer({size:t*4,usage:o|f,label:"residual"}),this.bufTheta=n.createBuffer({size:s*4,usage:o|m|f,label:"theta"}),this.bufPartial=n.createBuffer({size:s*this.numChunks*4,usage:o,label:"partial"}),this.bufLoss=n.createBuffer({size:Z*this.numChunks*4,usage:o|f,label:"loss partials"}),this.uniUpdate=n.createBuffer({size:48,usage:c|m,label:"uniform update"});let b=l=>n.createBuffer({size:48,usage:c|m,label:l});if(this.variant==="optimized"){let l=this.colsPerBlock(t);for(let u=0;u<s;u+=l){let d=Math.min(l,s-u),v=h(e.subarray(u*t,(u+d)*t),o|m,`X block ${u}`),y=b(`uniform block ${u}`),B=n.createBindGroup({layout:this.pipes.residual.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:y}},{binding:1,resource:{buffer:v}},{binding:2,resource:{buffer:this.bufY}},{binding:3,resource:{buffer:this.bufTheta}},{binding:4,resource:{buffer:this.bufR}}]}),w=n.createBindGroup({layout:this.pipes.gradient.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:y}},{binding:1,resource:{buffer:v}},{binding:2,resource:{buffer:this.bufR}},{binding:3,resource:{buffer:this.bufPartial}}]});this.blocks.push({buf:v,col0:u,ncols:d,uni:y,bgRes:B,bgGrad:w})}this.bgUpdate=n.createBindGroup({layout:this.pipes.update.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:this.uniUpdate}},{binding:1,resource:{buffer:this.bufPartial}},{binding:2,resource:{buffer:this.bufTheta}}]})}else{if(t*s*4>this.limits.maxStorageBufferBindingSize)throw new Error("naive variant needs X in a single storage binding");let l=h(e,o|m,"X (row-major)"),u=b("uniform naive"),d=n.createBindGroup({layout:this.pipes.residual.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:u}},{binding:1,resource:{buffer:l}},{binding:2,resource:{buffer:this.bufY}},{binding:3,resource:{buffer:this.bufTheta}},{binding:4,resource:{buffer:this.bufR}}]}),v=n.createBindGroup({layout:this.pipes.gradient.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:u}},{binding:1,resource:{buffer:l}},{binding:2,resource:{buffer:this.bufR}},{binding:3,resource:{buffer:this.bufTheta}}]});this.blocks.push({buf:l,col0:0,ncols:s,uni:u,bgRes:d,bgGrad:v})}this.bgSumsq=[],this.uniSumsq=[];let g=0;for(let l=0;l<t;l++)g+=r[l];this.ybar=g/t;let p=0;for(let l=0;l<t;l++){let u=r[l]-this.ybar;p+=u*u}return this.sst=p,await n.queue.onSubmittedWorkDone(),this.timings.uploadMs=A()-i,this.timings.uploadMs}writeUniforms(e){let r=this.device.queue,t=(s,n,i,o)=>{let m=new ArrayBuffer(48),f=new Uint32Array(m),c=new Float32Array(m);return f[0]=this.n,f[1]=this.p,f[2]=s,f[3]=n,f[4]=this.numChunks,f[5]=this.chunkRows,f[6]=i,f[7]=o,c[8]=e/this.n,c[9]=1/this.n,m};this.blocks.forEach((s,n)=>r.writeBuffer(s.uni,0,t(s.col0,s.ncols,n===0?1:0,0))),this.variant==="optimized"&&r.writeBuffer(this.uniUpdate,0,t(0,this.p,1,0))}ensureSumsqSlots(e){let r=this.device;for(;this.bgSumsq.length<e;){let t=this.bgSumsq.length,s=r.createBuffer({size:48,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST,label:`uniform sumsq ${t}`}),n=new ArrayBuffer(48),i=new Uint32Array(n);i[0]=this.n,i[1]=this.p,i[4]=this.numChunks,i[5]=this.chunkRows,i[7]=t*this.numChunks,r.queue.writeBuffer(s,0,n),this.uniSumsq.push(s),this.bgSumsq.push(r.createBindGroup({layout:this.pipes.sumsq.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:s}},{binding:1,resource:{buffer:this.bufR}},{binding:2,resource:{buffer:this.bufLoss}}]}))}}encodeResidual(e){e.setPipeline(this.pipes.residual);for(let r of this.blocks)e.setBindGroup(0,r.bgRes),e.dispatchWorkgroups(Math.ceil(this.n/J))}encodeEpoch(e,r){if(this.encodeResidual(e),r>=0&&(e.setPipeline(this.pipes.sumsq),e.setBindGroup(0,this.bgSumsq[r]),e.dispatchWorkgroups(this.numChunks)),this.variant==="optimized"){e.setPipeline(this.pipes.gradient);for(let t of this.blocks)e.setBindGroup(0,t.bgGrad),e.dispatchWorkgroups(this.numChunks,t.ncols);e.setPipeline(this.pipes.update),e.setBindGroup(0,this.bgUpdate),e.dispatchWorkgroups(Math.ceil(this.p/64))}else e.setPipeline(this.pipes.gradient),e.setBindGroup(0,this.blocks[0].bgGrad),e.dispatchWorkgroups(Math.ceil(this.p/64))}async fit(e){let r=this.device,{epochs:t,alpha:s}=e,n=e.lossEvery??0,i=Math.max(1,e.epochsPerSubmit??10);this.writeUniforms(s),r.queue.writeBuffer(this.bufTheta,0,new Float32Array(this.p));let o=[];if(n>0)for(let M=0;M<t;M+=n)o.push(M);if(o.length+1>Z)throw new Error("too many loss records");this.ensureSumsqSlots(o.length+1);let m=new Map(o.map((M,x)=>[M,x]));await r.queue.onSubmittedWorkDone();let f=Math.ceil(t/i),c=this.hasTimestamps,h=c?r.createQuerySet({type:"timestamp",count:f*2}):null,b=c?r.createBuffer({size:f*2*8,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC}):null,g=[];for(let M=0;M<f;M++){let x=r.createCommandEncoder(),G=x.beginComputePass(c?{timestampWrites:{querySet:h,beginningOfPassWriteIndex:2*M,endOfPassWriteIndex:2*M+1}}:void 0);for(let C=M*i;C<Math.min(t,(M+1)*i);C++)this.encodeEpoch(G,m.get(C)??-1);G.end(),g.push(x.finish())}let p=A();for(let M of g)r.queue.submit([M]);await r.queue.onSubmittedWorkDone();let l=A()-p,u=null;if(c){let M=r.createCommandEncoder();M.resolveQuerySet(h,0,f*2,b,0);let x=r.createBuffer({size:f*2*8,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});M.copyBufferToBuffer(b,0,x,0,f*2*8),r.queue.submit([M.finish()]),await x.mapAsync(GPUMapMode.READ);let G=new BigInt64Array(x.getMappedRange().slice(0));x.unmap(),x.destroy();let C=0n;for(let z=0;z<f;z++)C+=G[2*z+1]-G[2*z];u=Number(C)/1e6,h.destroy(),b.destroy()}let d=o.length;{let M=r.createCommandEncoder(),x=M.beginComputePass();this.encodeResidual(x),x.setPipeline(this.pipes.sumsq),x.setBindGroup(0,this.bgSumsq[d]),x.dispatchWorkgroups(this.numChunks),x.end(),r.queue.submit([M.finish()])}let v=o.length+1,y=A(),B=r.createCommandEncoder(),w=r.createBuffer({size:this.p*4,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST}),P=r.createBuffer({size:v*this.numChunks*4,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});B.copyBufferToBuffer(this.bufTheta,0,w,0,this.p*4),B.copyBufferToBuffer(this.bufLoss,0,P,0,v*this.numChunks*4),r.queue.submit([B.finish()]),await w.mapAsync(GPUMapMode.READ);let _=new Float32Array(w.getMappedRange().slice(0));w.unmap();let S=A()-y;await P.mapAsync(GPUMapMode.READ);let F=new Float32Array(P.getMappedRange().slice(0));P.unmap(),w.destroy(),P.destroy();let R=M=>{let x=0;for(let G=0;G<this.numChunks;G++)x+=F[M*this.numChunks+G];return x/this.n},k=R(d);return{theta:_,mse:k,r2:1-k*this.n/this.sst,lossHistory:o.map((M,x)=>({epoch:M,mse:R(x)})),timings:{trainMs:l,msPerEpoch:l/t,gpuMs:u,downloadMs:S}}}disposeData(){for(let e of this.blocks)e.buf.destroy(),e.uni.destroy();this.blocks=[];for(let e of[this.bufY,this.bufR,this.bufTheta,this.bufPartial,this.bufLoss,this.uniUpdate])e?.destroy();for(let e of this.uniSumsq)e.destroy();this.bgSumsq=[],this.uniSumsq=[]}dispose(){this.disposeData(),this.device.destroy()}};var _e=1.7320508075688772,D=1,Be=2,Pe=3,ke=.5,Se=1;function Ge(a){return a^=a>>>16,a=Math.imul(a,2146121005),a^=a>>>15,a=Math.imul(a,2221713035),a^=a>>>16,a>>>0}function E(a,e){let r=Math.imul(a+1,2654435761)>>>0^e;return Ge(r>>>0)/4294967296}function q(a,e){let r=e*4;return(E(a,r)+E(a,r+1)+E(a,r+2)+E(a,r+3)-2)*_e}function Ae(a){let e=new Float64Array(a+1);for(let r=0;r<a;r++)e[r]=E(Be,r)*2-1;return e[a]=Se,e}function I(a,e,r){let t=e+1,s=new Float32Array(a*t);if(r==="row")for(let n=0;n<a;n++){let i=n*t,o=n*e;for(let m=0;m<e;m++)s[i+m]=q(D,o+m);s[i+e]=1}else{for(let n=0;n<e;n++){let i=n*a;for(let o=0;o<a;o++)s[i+o]=q(D,o*e+n)}s.fill(1,e*a,t*a)}return s}function W(a,e){let r=Ae(e),t=new Float32Array(a);for(let s=0;s<a;s++){let n=s*e,i=0;for(let o=0;o<e;o++)i+=Math.fround(q(D,n+o))*r[o];i+=1*r[e],i+=ke*q(Pe,s),t[s]=i}return t}function ee(a){let e=0,r=Math.min(a.n,1e3);for(let s=0;s<r;s++)for(let n=0;n<a.p;n++)e+=a.layout==="row"?a.x[s*a.p+n]:a.x[n*a.n+s];let t=0;for(let s=0;s<r;s++)t+=a.y[s];return{x:e,y:t}}function re(a,e,r){let t=new Float32Array(e*r);for(let s=0;s<e;s++)for(let n=0;n<r;n++)t[n*e+s]=a[s*r+n];return t}function te(a,e,r,t,s,n,i){let o=(u,d)=>s==="row"?a[u*t+d]:a[d*r+u],m=new Float64Array(t),f=new Float64Array(r),c=new Float64Array(t),h=[],b=()=>{let u=0;for(let d=0;d<r;d++){let v=0;for(let y=0;y<t;y++)v+=o(d,y)*m[y];f[d]=v-e[d],u+=f[d]*f[d]}return u/r};for(let u=0;u<n;u++){h.push(b()),c.fill(0);for(let d=0;d<r;d++)for(let v=0;v<t;v++)c[v]+=o(d,v)*f[d];for(let d=0;d<t;d++)m[d]-=i/r*c[d]}let g=b(),p=0;for(let u=0;u<r;u++)p+=e[u];p/=r;let l=0;for(let u=0;u<r;u++)l+=(e[u]-p)**2;return{theta:m,mse:g,r2:1-g*r/l,lossHistory:h}}function se(a,e,r,t,s=60){let n=(f,c)=>t==="row"?a[f*r+c]:a[c*e+f],i=new Float64Array(r).fill(1/Math.sqrt(r)),o=new Float64Array(r),m=0;for(let f=0;f<s;f++){o.fill(0);for(let h=0;h<e;h++){let b=0;for(let g=0;g<r;g++)b+=n(h,g)*i[g];for(let g=0;g<r;g++)o[g]+=n(h,g)*b}let c=0;for(let h=0;h<r;h++)o[h]/=e,c+=o[h]*o[h];m=Math.sqrt(c),i=o.map(h=>h/m)}return m}function ae(a,e,r){for(let t=0;t<r;t++){let s=0;for(let o=0;o<e;o++)s+=a[o*r+t];s/=e;let n=0;for(let o=0;o<e;o++){let m=a[o*r+t]-s;n+=m*m}let i=Math.sqrt(n/e);i===0&&(i=1);for(let o=0;o<e;o++)a[o*r+t]=(a[o*r+t]-s)/i}}function ne(a,e,r){let t=r+1,s=new Float32Array(e*t);for(let n=0;n<e;n++){for(let i=0;i<r;i++)s[n*t+i]=a[n*r+i];s[n*t+r]=1}return s}async function oe(a){let r=(await(await fetch(a)).text()).trim().split(`
`),t=r[0].split(","),s=["longitude","latitude","housing_median_age","total_rooms","total_bedrooms","population","households","median_income"],n=s.map(p=>t.indexOf(p)),i=t.indexOf("median_house_value"),o=r.length-1,m=s.length,f=new Float64Array(o*m),c=new Float32Array(o);for(let p=0;p<o;p++){let l=r[p+1].split(",");for(let u=0;u<m;u++)f[p*m+u]=l[n[u]]===""?NaN:parseFloat(l[n[u]]);c[p]=Math.fround(parseFloat(l[i])/1e5)}let h=s.indexOf("total_bedrooms"),b=[];for(let p=0;p<o;p++)Number.isNaN(f[p*m+h])||b.push(f[p*m+h]);b.sort((p,l)=>p-l);let g=b.length%2?b[b.length>>1]:(b[b.length/2-1]+b[b.length/2])/2;for(let p=0;p<o;p++)Number.isNaN(f[p*m+h])&&(f[p*m+h]=g);return ae(f,o,m),T("california",ne(f,o,m),c,o,m+1)}async function ie(a){let t=(await fetch(a)).body.pipeThrough(new DecompressionStream("gzip")).pipeThrough(new TextDecoderStream).getReader(),s="",n=0,i=[],o=new Float64Array(55*65536),m=0,f=y=>{if(!y)return;let B=y.split(",");for(let w=0;w<55;w++)o[m*55+w]=+B[w];m++,n++,m===65536&&(i.push(o),o=new Float64Array(55*65536),m=0)};for(;;){let{value:y,done:B}=await t.read();if(B)break;s+=y;let w;for(;(w=s.indexOf(`
`))>=0;)f(s.slice(0,w)),s=s.slice(w+1)}f(s.trim()),i.push(o.slice(0,m*55));let c=n,h=53,b=new Float64Array(c*h),g=new Float64Array(c),p=0;for(let y of i){let B=y.length/55;for(let w=0;w<B;w++,p++){g[p]=y[w*55];let P=0;for(let _=1;_<55;_++)_!==54&&(b[p*h+P++]=y[w*55+_])}}let l=0;for(let y=0;y<c;y++)l+=g[y];l/=c;let u=0;for(let y=0;y<c;y++)u+=(g[y]-l)**2;let d=Math.sqrt(u/c),v=new Float32Array(c);for(let y=0;y<c;y++)v[y]=Math.fround((g[y]-l)/d);return ae(b,c,h),T("covertype",ne(b,c,h),v,c,h+1)}var le=new Map;function T(a,e,r,t,s,n){let i=n??1/se(e,t,s,"row"),o={name:a,n:t,p:s,d:s-1,xRow:e,y:r,alpha:i};return le.set(a,o),o}var U=null;function O(a,e){if(a.dataset&&a.dataset!=="synthetic"){let n=le.get(a.dataset);if(!n)throw new Error(`dataset ${a.dataset} is not registered`);return{x:e==="row"?n.xRow:re(n.xRow,n.n,n.p),y:n.y,n:n.n,p:n.p,alpha:a.alpha??n.alpha,dsName:n.name}}let r=a.n,t=a.d,s=`synthetic:${r}:${t}:${e}`;return(!U||U.key!==s)&&(U=null,U={key:s,x:I(r,t,e),y:W(r,t)}),{x:U.x,y:U.y,n:r,p:t+1,alpha:a.alpha??.1,dsName:"synthetic"}}function Ce(){U=null}function Re(a){let e=[...a].sort((t,s)=>t-s),r=e.length>>1;return e.length%2?e[r]:(e[r-1]+e[r])/2}async function ue(a,e){let r=e==="optimized"?"col":"row",t=performance.now(),s=await j.create({variant:e}),n=O(a,r),i={platform:`webgpu-${e}`,dataset:n.dsName,n:n.n,d:n.p-1,p:n.p,epochs:a.epochs,alpha:n.alpha,status:"ok",adapter:{...s.adapterInfo,limits:s.limits,timestamps:s.hasTimestamps}};try{i.dataChecksum=ee({n:n.n,p:n.p,layout:r,x:n.x,y:n.y});let o=performance.now();await s.setData(n.x,n.y,n.n,n.p),await s.fit({epochs:2,alpha:n.alpha});let m=performance.now()-o;i.setup={deviceInitMs:s.timings.deviceInitMs,compileMs:s.timings.compileMs,warmupMs:m};let f=[],c;for(let h=0;h<a.reps;h++){let b=await s.setData(n.x,n.y,n.n,n.p);c=await s.fit({epochs:a.epochs,alpha:n.alpha}),f.push({transferInMs:b,trainMs:c.timings.trainMs,msPerEpoch:c.timings.msPerEpoch,gpuMs:c.timings.gpuMs,transferOutMs:c.timings.downloadMs,totalMs:b+c.timings.trainMs+c.timings.downloadMs})}if(i.reps=f,i.median=N(f),i.mse=c.mse,i.r2=c.r2,i.thetaHead=Array.from(c.theta.slice(0,5)),i.thetaNorm=Math.sqrt(c.theta.reduce((h,b)=>h+b*b,0)),a.lossEvery){let h=await s.fit({epochs:a.epochs,alpha:n.alpha,lossEvery:a.lossEvery});i.lossHistory=h.lossHistory}}catch(o){i.status="error",i.error=String(o?.message??o)}finally{s.dispose()}return i}function N(a){let e=t=>Re(a.map(t)),r=a.every(t=>t.gpuMs!==null)?e(t=>t.gpuMs):null;return{transferInMs:e(t=>t.transferInMs),trainMs:e(t=>t.trainMs),msPerEpoch:e(t=>t.msPerEpoch),gpuMs:r,transferOutMs:e(t=>t.transferOutMs),totalMs:e(t=>t.totalMs)}}async function ce(a,e){let r=O(a,"row"),t={platform:`tfjs-${e}`,dataset:r.dsName,n:r.n,d:r.p-1,p:r.p,epochs:a.epochs,alpha:r.alpha,status:"ok"};try{let s=performance.now();if(await tf.setBackend(e),await tf.ready(),tf.getBackend()!==e)throw new Error(`backend ${e} unavailable (got ${tf.getBackend()})`);let n=performance.now()-s,{n:i,p:o,alpha:m}=r,f=0;for(let u=0;u<i;u++)f+=r.y[u];f/=i;let c=0;for(let u=0;u<i;u++)c+=(r.y[u]-f)**2;let h=async(u,d)=>{let v=performance.now(),y=tf.tensor2d(r.x,[i,o]),B=tf.tensor2d(r.y,[i,1]),w=tf.variable(tf.zeros([o,1]));await y.slice([0,0],[1,1]).data(),await B.slice([0,0],[1,1]).data();let P=performance.now()-v,_=m/i,S=performance.now();for(let x=0;x<u;x++)tf.tidy(()=>{let G=tf.sub(tf.matMul(y,w),B),C=tf.matMul(y,G,!0,!1);w.assign(tf.sub(w,tf.mul(C,_)))});let F=await w.data(),R=performance.now()-S,k=0,M=NaN;return d&&(M=(await tf.tidy(()=>tf.mean(tf.square(tf.sub(tf.matMul(y,w),B)))).data())[0]),y.dispose(),B.dispose(),w.dispose(),{transferInMs:P,wall:R,readMs:k,thetaHost:F,mse:M}},b=performance.now();await h(2,!1);let g=performance.now()-b;t.setup={deviceInitMs:0,compileMs:0,warmupMs:g,backendInitMs:n};let p=[],l;for(let u=0;u<a.reps;u++)l=await h(a.epochs,!0),p.push({transferInMs:l.transferInMs,trainMs:l.wall,msPerEpoch:l.wall/a.epochs,gpuMs:null,transferOutMs:l.readMs,totalMs:l.transferInMs+l.wall});t.reps=p,t.median=N(p),t.mse=l.mse,t.r2=1-l.mse*i/c,t.thetaHead=Array.from(l.thetaHost.slice(0,5)),t.thetaNorm=Math.sqrt(Array.from(l.thetaHost).reduce((u,d)=>u+d*d,0))}catch(s){t.status="error",t.error=String(s?.message??s)}return t}async function Ue(a){let e=O(a,"row"),r={platform:"cpu-js",dataset:e.dsName,n:e.n,d:e.p-1,p:e.p,epochs:a.epochs,alpha:e.alpha,status:"ok"};try{let{n:t,p:s,alpha:n,x:i,y:o}=e,m=o.reduce((p,l)=>p+l,0)/t,f=0;for(let p=0;p<t;p++)f+=(o[p]-m)**2;let c=p=>{let l=new Float64Array(s),u=new Float64Array(s),d=new Float32Array(t),v=performance.now();for(let w=0;w<p;w++){u.fill(0);for(let _=0;_<t;_++){let S=_*s,F=0;for(let k=0;k<s;k++)F+=i[S+k]*l[k];let R=F-o[_];d[_]=R;for(let k=0;k<s;k++)u[k]+=i[S+k]*R}let P=n/t;for(let _=0;_<s;_++)l[_]-=P*u[_]}let y=performance.now()-v,B=0;for(let w=0;w<t;w++){let P=0,_=w*s;for(let S=0;S<s;S++)P+=i[_+S]*l[S];B+=(P-o[w])**2}return{wall:y,theta:l,mse:B/t}},h=performance.now();c(2),r.setup={deviceInitMs:0,compileMs:0,warmupMs:performance.now()-h};let b=[],g;for(let p=0;p<a.reps;p++)g=c(a.epochs),b.push({transferInMs:0,trainMs:g.wall,msPerEpoch:g.wall/a.epochs,gpuMs:null,transferOutMs:0,totalMs:g.wall}),await new Promise(l=>setTimeout(l,0));r.reps=b,r.median=N(b),r.mse=g.mse,r.r2=1-g.mse*t/f,r.thetaHead=Array.from(g.theta.slice(0,5)),r.thetaNorm=Math.sqrt(Array.from(g.theta).reduce((p,l)=>p+l*l,0))}catch(t){r.status="error",r.error=String(t?.message??t)}return r}async function Fe(a){switch(a.platform){case"webgpu-optimized":return ue(a,"optimized");case"webgpu-naive":return ue(a,"naive");case"tfjs-webgpu":return ce(a,"webgpu");case"tfjs-webgl":return ce(a,"webgl");case"cpu-js":return Ue(a)}}async function je(){let a={userAgent:navigator.userAgent,hardwareConcurrency:navigator.hardwareConcurrency,deviceMemoryGB:navigator.deviceMemory??null},e=await navigator.gpu?.requestAdapter();return e&&(a.adapter={vendor:e.info.vendor,architecture:e.info.architecture,device:e.info.device,description:e.info.description,subgroupMinSize:e.info.subgroupMinSize,subgroupMaxSize:e.info.subgroupMaxSize,features:[...e.features],limits:{maxStorageBufferBindingSize:e.limits.maxStorageBufferBindingSize,maxBufferSize:e.limits.maxBufferSize,maxComputeInvocationsPerWorkgroup:e.limits.maxComputeInvocationsPerWorkgroup,maxComputeWorkgroupStorageSize:e.limits.maxComputeWorkgroupStorageSize}}),typeof tf<"u"&&(a.tfjsVersion=tf.version?.tfjs??tf.version),a}async function Ee(a,e,r,t,s,n){let i=s==="optimized"?"col":"row",o=I(a,e,i),m=W(a,e),f=e+1,c=te(o,m,a,f,i,r,t),h=await j.create({variant:s,maxBindingBytes:n});try{await h.setData(o,m,a,f);let b=await h.fit({epochs:r,alpha:t,lossEvery:Math.max(1,Math.floor(r/10))}),g=0,p=0;for(let d=0;d<f;d++){let v=Math.abs(b.theta[d]-c.theta[d]);g=Math.max(g,v),p=Math.max(p,v/Math.max(1e-6,Math.abs(c.theta[d])))}let l=Math.abs(b.mse-c.mse)/c.mse,u=0;for(let d of b.lossHistory)u=Math.max(u,Math.abs(d.mse-c.lossHistory[d.epoch])/c.lossHistory[d.epoch]);return{variant:s,n:a,d:e,epochs:r,maxBindingBytes:n??null,blocks:n?Math.ceil(f/Math.max(1,Math.floor(n/(4*a)))):1,maxAbsThetaErr:g,maxRelThetaErr:p,mseGpu:b.mse,mseCpu:c.mse,mseRelErr:l,r2Gpu:b.r2,r2Cpu:c.r2,maxLossHistRelErr:u}}finally{h.dispose()}}return be(ze);})();
