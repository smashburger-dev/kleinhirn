import { T as e, d as t, l as n, o as r, s as i, u as a, w as o } from "./kleinhirn.js";
import { t as s } from "./half-CZpVF5nk.js";
//#region \0rolldown/runtime.js
var c = Object.defineProperty, l = (e, t) => {
	let n = {};
	for (var r in e) c(n, r, {
		get: e[r],
		enumerable: !0
	});
	return t || c(n, Symbol.toStringTag, { value: "Module" }), n;
}, u = "{{ENABLE}}override TOTAL:u32=1u;override N:u32=384u;override MODE:u32=0u;override L:u32=128u;@group(0)@binding(0)var<storage,read_write>dst:array<{{F}}>;@group(0)@binding(1)var<storage,read>src:array<{{F}}>;@compute@workgroup_size(64)fn main(@builtin(global_invocation_id)gid:vec3<u32>,@builtin(num_workgroups)nwg:vec3<u32>,){for(var i=gid.x;i<TOTAL;i+=64u*nwg.x){let s=select(src[i],src[(i/(N*L))*N+i%N],MODE==1u);dst[i]={{F}}(f32(dst[i])+f32(s));}}", d = "{{ENABLE}}override L:u32=128u;override H:u32=6u;override D:u32=64u;override SCALE:f32=13.856406;@group(0)@binding(0)var<storage,read>qkv:array<{{F}}>;@group(0)@binding(1)var<storage,read>posKey:array<{{F}}>;@group(0)@binding(2)var<storage,read>posQuery:array<{{F}}>;@group(0)@binding(3)var<storage,read>relidx:array<u32>;@group(0)@binding(4)var<storage,read>mask:array<f32>;@group(0)@binding(5)var<storage,read_write>ctx:array<{{F}}>;var<workgroup>scores:array<f32,L>;var<workgroup>red:array<f32,64>;const LOWEST=-3.40282346638528859812e38f;@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let h=wid.x;let i=wid.y;let b=i/L;let il=i-b*L;let kbase=b*L;let hd=H*D;let qb=i*3u*hd+h*D;var qreg:array<f32,64>;for(var d=0u;d<D;d+=1u){qreg[d]=f32(qkv[qb+d]);}if(mask[i]<=0.5){for(var d=lid.x;d<D;d+=64u){ctx[i*hd+h*D+d]={{F}}(0.0);}return;}for(var j=lid.x;j<L;j+=64u){if(mask[kbase+j]<=0.5){scores[j]=0.0;continue;}var s=0.0;let p=relidx[il*L+j]*hd;let kb=(kbase+j)*3u*hd+(H+h)*D;let pk=p+h*D;let pq=p+h*D;for(var d=0u;d+3u<D;d+=4u){let q0=qreg[d];let q1=qreg[d+1u];let q2=qreg[d+2u];let q3=qreg[d+3u];let k0=f32(qkv[kb+d]);let k1=f32(qkv[kb+d+1u]);let k2=f32(qkv[kb+d+2u]);let k3=f32(qkv[kb+d+3u]);s+=q0*k0+q1*k1+q2*k2+q3*k3;s+=q0*f32(posKey[pk+d])+q1*f32(posKey[pk+d+1u])+q2*f32(posKey[pk+d+2u])+q3*f32(posKey[pk+d+3u]);s+=k0*f32(posQuery[pq+d])+k1*f32(posQuery[pq+d+1u])+k2*f32(posQuery[pq+d+2u])+k3*f32(posQuery[pq+d+3u]);}for(var d=D-D%4u;d<D;d+=1u){let q0=qreg[d];let k0=f32(qkv[kb+d]);s+=q0*k0;s+=q0*f32(posKey[pk+d]);s+=k0*f32(posQuery[pq+d]);}scores[j]=s/SCALE;}workgroupBarrier();var m=LOWEST;for(var j=lid.x;j<L;j+=64u){if(mask[kbase+j]>0.5){m=max(m,scores[j]);}}red[lid.x]=m;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]=max(red[lid.x],red[lid.x+o]);}workgroupBarrier();}let mx=red[0];workgroupBarrier();var sum=0.0;for(var j=lid.x;j<L;j+=64u){var e=0.0;if(mask[kbase+j]>0.5){e=exp(scores[j]-mx);}scores[j]=e;sum+=e;}red[lid.x]=sum;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]+=red[lid.x+o];}workgroupBarrier();}let invTotal=select(0.0,1.0/red[0],red[0]>0.0);workgroupBarrier();for(var d=lid.x;d<D;d+=64u){let vb=(2u*H+h)*D+d;var acc0=0.0;var acc1=0.0;var acc2=0.0;var acc3=0.0;for(var j=0u;j+3u<L;j+=4u){let s0=scores[j];let s1=scores[j+1u];let s2=scores[j+2u];let s3=scores[j+3u];if(s0!=0.0){acc0+=s0*f32(qkv[(kbase+j+0u)*3u*hd+vb]);}if(s1!=0.0){acc1+=s1*f32(qkv[(kbase+j+1u)*3u*hd+vb]);}if(s2!=0.0){acc2+=s2*f32(qkv[(kbase+j+2u)*3u*hd+vb]);}if(s3!=0.0){acc3+=s3*f32(qkv[(kbase+j+3u)*3u*hd+vb]);}}for(var j=L-L%4u;j<L;j+=1u){let s0=scores[j];if(s0!=0.0){acc0+=s0*f32(qkv[(kbase+j)*3u*hd+vb]);}}var acc=(acc0+acc1+acc2+acc3)*invTotal;ctx[i*hd+h*D+d]={{F}}(acc);}}", f = "{{ENABLE}}override L:u32=128u;override H:u32=12u;override D:u32=64u;override ROWS:u32=128u;override KVH:u32=0u;@group(0)@binding(0)var<storage,read>probs:array<vec4<f32>>;@group(0)@binding(1)var<storage,read>qkv:array<vec4<{{F}}>>;@group(0)@binding(2)var<storage,read>mask:array<f32>;@group(0)@binding(3)var<storage,read>kinfo:array<u32>;@group(0)@binding(4)var<storage,read_write>ctx:array<{{F}}>;var<workgroup>sa:array<vec4<f32>,256>;var<workgroup>sb:array<vec4<{{F}}>,256>;var<workgroup>keyFirst:u32;var<workgroup>keyLast:u32;@compute@workgroup_size(8,8)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let nd=D/32u;let h=wid.x/nd;let dt=wid.x%nd;let tid=lid.y*8u+lid.x;let row0=wid.y*32u;let kbase=(row0/L)*L;let tileRow=lid.y*4u;let L4=L/4u;let D4=D/4u;let kvh=select(KVH,H,KVH==0u);let kh=h/(H/kvh);let row4=(H+2u*kvh)*D4;var acc:array<vec4<f32>,4>;if(tid==0u){keyFirst=kinfo[2u*(row0/L)];}let first=workgroupUniformLoad(&keyFirst);if(tid==0u){keyLast=kinfo[2u*(row0/L)+1u];}let last=workgroupUniformLoad(&keyLast);for(var t4=0u;t4<L4;t4+=8u){if(first>=L||t4*4u>last||t4*4u+31u<first){continue;}for(var run=tid;run<256u;run+=64u){let r=row0+run/8u;sa[run]=select(vec4<f32>(0.0),probs[(r*H+h)*L4+t4+run%8u],r<ROWS);let key=kbase+t4*4u+run/8u;sb[run]=select(vec4<{{F}}>(0.0),qkv[key*row4+(H+kvh+kh)*D4+dt*8u+run%8u],mask[key]>0.5);}workgroupBarrier();for(var k4=0u;k4<8u;k4+=1u){let b0=vec4<f32>(sb[(k4*4u)*8u+lid.x]);let b1=vec4<f32>(sb[(k4*4u+1u)*8u+lid.x]);let b2=vec4<f32>(sb[(k4*4u+2u)*8u+lid.x]);let b3=vec4<f32>(sb[(k4*4u+3u)*8u+lid.x]);for(var i=0u;i<4u;i+=1u){let av=sa[(tileRow+i)*8u+k4];acc[i]=b0*av.x+acc[i];acc[i]=b1*av.y+acc[i];acc[i]=b2*av.z+acc[i];acc[i]=b3*av.w+acc[i];}}workgroupBarrier();}let col=h*D+dt*32u+lid.x*4u;for(var i=0u;i<4u;i+=1u){let row=row0+tileRow+i;if(row>=ROWS){continue;}for(var c=0u;c<4u;c+=1u){ctx[row*H*D+col+c]={{F}}(acc[i][c]);}}}", p = "{{ENABLE}}override H:u32=12u;override D:u32=64u;override ROWS:u32=128u;override NM:u32=256u;override MOFF:u32=0u;override PART:u32=0u;override L:u32=128u;@group(0)@binding(0)var<storage,read>qkv:array<vec4<{{F}}>>;@group(0)@binding(1)var<storage,read>table:array<vec4<{{F}}>>;@group(0)@binding(2)var<storage,read>kinfo:array<u32>;@group(0)@binding(3)var<storage,read>relidx:array<u32>;@group(0)@binding(4)var<storage,read_write>rel:array<f32>;var<workgroup>sa:array<vec4<{{F}}>,256>;var<workgroup>sw:array<vec4<{{F}}>,512>;var<workgroup>tileLive:u32;@compute@workgroup_size(16,8)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let nmt=(NM+63u)/64u;let h=wid.x/nmt;let m0=(wid.x%nmt)*64u;let tid=lid.y*16u+lid.x;let row0=wid.y*32u;let tileRow=lid.y*4u;let D4=D/4u;let hd4=H*D4;let row4=3u*hd4;if(tid==0u){let b=row0/L;let first=kinfo[2u*b];let last=kinfo[2u*b+1u];var live=0u;if(first<L){let lo=relidx[first*L+last]-MOFF;let hi=relidx[last*L+first]-MOFF;live=select(0u,1u,m0<=hi&&m0+63u>=lo);}tileLive=live;}if(workgroupUniformLoad(&tileLive)==0u){return;}var acc:array<vec4<f32>,4>;for(var t4=0u;t4<D4;t4+=8u){for(var run=tid;run<256u;run+=128u){let r=row0+run/8u;sa[run]=select(vec4<{{F}}>(0.0),qkv[r*row4+(PART*H+h)*D4+t4+run%8u],r<ROWS);}let ng=tid/8u;let kv=tid%8u;var m:array<vec4<{{F}}>,4>;for(var q=0u;q<4u;q+=1u){let mm=m0+ng*4u+q;m[q]=select(vec4<{{F}}>(0.0),table[(MOFF+mm)*hd4+h*D4+t4+kv],mm<NM);}for(var e=0u;e<4u;e+=1u){sw[(kv*4u+e)*16u+ng]=vec4<{{F}}>(m[0][e],m[1][e],m[2][e],m[3][e]);}workgroupBarrier();for(var k4=0u;k4<8u;k4+=1u){let b0=vec4<f32>(sw[(k4*4u)*16u+lid.x]);let b1=vec4<f32>(sw[(k4*4u+1u)*16u+lid.x]);let b2=vec4<f32>(sw[(k4*4u+2u)*16u+lid.x]);let b3=vec4<f32>(sw[(k4*4u+3u)*16u+lid.x]);for(var i=0u;i<4u;i+=1u){let av=vec4<f32>(sa[(tileRow+i)*8u+k4]);acc[i]=b0*av.x+acc[i];acc[i]=b1*av.y+acc[i];acc[i]=b2*av.z+acc[i];acc[i]=b3*av.w+acc[i];}}workgroupBarrier();}let mc=m0+lid.x*4u;for(var i=0u;i<4u;i+=1u){let row=row0+tileRow+i;if(row>=ROWS){continue;}for(var c=0u;c<4u;c+=1u){if(mc+c<NM){rel[(row*H+h)*NM+mc+c]=acc[i][c];}}}}", m = "{{ENABLE}}override L:u32=128u;override H:u32=12u;override D:u32=64u;override SCALE:f32=0.125;override ROWS:u32=128u;override KVH:u32=0u;@group(0)@binding(0)var<storage,read>qkv:array<vec4<{{F}}>>;@group(0)@binding(1)var<storage,read>kinfo:array<u32>;@group(0)@binding(2)var<storage,read_write>scores:array<f32>;var<workgroup>sa:array<vec4<{{F}}>,256>;var<workgroup>sw:array<vec4<{{F}}>,512>;var<workgroup>tileLive:u32;@compute@workgroup_size(16,8)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let nkt=(L+63u)/64u;let h=wid.x/nkt;let j0=(wid.x%nkt)*64u;let tid=lid.y*16u+lid.x;let row0=wid.y*32u;let kbase=(row0/L)*L;let tileRow=lid.y*4u;let D4=D/4u;let kvh=select(KVH,H,KVH==0u);let kh=h/(H/kvh);let row4=(H+2u*kvh)*D4;if(tid==0u){let b=row0/L;let first=kinfo[2u*b];let last=kinfo[2u*b+1u];tileLive=select(0u,1u,first<L&&j0<=last&&j0+63u>=first);}if(workgroupUniformLoad(&tileLive)==0u){return;}var acc:array<vec4<f32>,4>;for(var t4=0u;t4<D4;t4+=8u){for(var run=tid;run<256u;run+=128u){let r=row0+run/8u;sa[run]=select(vec4<{{F}}>(0.0),qkv[r*row4+h*D4+t4+run%8u],r<ROWS);}let ng=tid/8u;let kv=tid%8u;var m:array<vec4<{{F}}>,4>;for(var q=0u;q<4u;q+=1u){let j=j0+ng*4u+q;m[q]=select(vec4<{{F}}>(0.0),qkv[(kbase+j)*row4+(H+kh)*D4+t4+kv],j<L);}for(var e=0u;e<4u;e+=1u){sw[(kv*4u+e)*16u+ng]=vec4<{{F}}>(m[0][e],m[1][e],m[2][e],m[3][e]);}workgroupBarrier();for(var k4=0u;k4<8u;k4+=1u){let b0=vec4<f32>(sw[(k4*4u)*16u+lid.x]);let b1=vec4<f32>(sw[(k4*4u+1u)*16u+lid.x]);let b2=vec4<f32>(sw[(k4*4u+2u)*16u+lid.x]);let b3=vec4<f32>(sw[(k4*4u+3u)*16u+lid.x]);for(var i=0u;i<4u;i+=1u){let av=vec4<f32>(sa[(tileRow+i)*8u+k4]);acc[i]=b0*av.x+acc[i];acc[i]=b1*av.y+acc[i];acc[i]=b2*av.z+acc[i];acc[i]=b3*av.w+acc[i];}}workgroupBarrier();}let j=j0+lid.x*4u;for(var i=0u;i<4u;i+=1u){let row=row0+tileRow+i;if(row>=ROWS){continue;}for(var c=0u;c<4u;c+=1u){if(j+c<L){scores[(row*H+h)*L+j+c]=acc[i][c]*SCALE;}}}}", h = "override L:u32=128u;override H:u32=12u;override WINDOW:u32=0u;override CAUSAL:u32=0u;@group(0)@binding(0)var<storage,read>mask:array<f32>;@group(0)@binding(1)var<storage,read_write>scores:array<f32>;var<workgroup>red:array<f32,64>;fn keep(il:u32,j:u32,kbase:u32)->bool{if(CAUSAL>0u&&j>il){return false;}var k=mask[kbase+j]>0.5;if(WINDOW>0u){let dist=select(il-j,j-il,j>il);k=k&&dist<=WINDOW;}return k;}@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let h=wid.x;let i=wid.y;let kbase=(i/L)*L;let il=i-kbase;let base=(i*H+h)*L;var m=-3.40282346638528859812e38f;for(var j=lid.x;j<L;j+=64u){if(keep(il,j,kbase)){m=max(m,scores[base+j]);}}red[lid.x]=m;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]=max(red[lid.x],red[lid.x+o]);}workgroupBarrier();}let mx=red[0];workgroupBarrier();var sum=0.0;for(var j=lid.x;j<L;j+=64u){var e=0.0;if(keep(il,j,kbase)){e=exp(scores[base+j]-mx);}scores[base+j]=e;sum+=e;}red[lid.x]=sum;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]+=red[lid.x+o];}workgroupBarrier();}let inv=select(0.0,1.0/red[0],mask[i]>0.5&&red[0]>0.0);for(var j=lid.x;j<L;j+=64u){scores[base+j]*=inv;}}", g = "override L:u32=128u;override H:u32=12u;override NM:u32=256u;override MOFF:u32=0u;override INVSCALE:f32=0.0721688;@group(0)@binding(0)var<storage,read>mask:array<f32>;@group(0)@binding(1)var<storage,read>relidx:array<u32>;@group(0)@binding(2)var<storage,read>c2p:array<f32>;@group(0)@binding(3)var<storage,read>p2c:array<f32>;@group(0)@binding(4)var<storage,read_write>scores:array<f32>;var<workgroup>red:array<f32,64>;@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let h=wid.x;let i=wid.y;let kbase=(i/L)*L;let il=i-kbase;let base=(i*H+h)*L;let cbase=(i*H+h)*NM;var m=-3.40282346638528859812e38f;for(var j=lid.x;j<L;j+=64u){if(mask[kbase+j]>0.5){let p=relidx[il*L+j]-MOFF;let s=scores[base+j]+(c2p[cbase+p]+p2c[((kbase+j)*H+h)*NM+p])*INVSCALE;scores[base+j]=s;m=max(m,s);}}red[lid.x]=m;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]=max(red[lid.x],red[lid.x+o]);}workgroupBarrier();}let mx=red[0];workgroupBarrier();var sum=0.0;for(var j=lid.x;j<L;j+=64u){var e=0.0;if(mask[kbase+j]>0.5){e=exp(scores[base+j]-mx);}scores[base+j]=e;sum+=e;}red[lid.x]=sum;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]+=red[lid.x+o];}workgroupBarrier();}let inv=select(0.0,1.0/red[0],mask[i]>0.5&&red[0]>0.0);for(var j=lid.x;j<L;j+=64u){scores[base+j]*=inv;}}", _ = "{{ENABLE}}override N:u32=384u;override L:u32=128u;override OFFSET:u32=0u;override MAXPOS:u32=0xffffffffu;override EPS:f32=1e-12;override MASKMUL:u32=0u;override POSIDS:u32=0u;@group(0)@binding(0)var<storage,read>word:array<{{F}}>;@group(0)@binding(1)var<storage,read>pos:array<{{F}}>;@group(0)@binding(2)var<storage,read>typ:array<{{F}}>;@group(0)@binding(3)var<storage,read>tt:array<u32>;@group(0)@binding(4)var<storage,read>weight:array<{{F}}>;@group(0)@binding(5)var<storage,read>bias:array<{{F}}>;@group(0)@binding(6)var<storage,read>mask:array<f32>;@group(0)@binding(7)var<storage,read_write>out:array<{{F}}>;var<workgroup>xs:array<f32,N>;var<workgroup>red:array<f32,64>;@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let row=wid.x;let base=row*N;let t=tt[row];let prow=select((row%L)+OFFSET,t>>16u,POSIDS==1u);let pbase=min(prow,MAXPOS-1u)*N;let tbase=(t&0xffffu)*N;var s=0.0;for(var i=lid.x;i<N;i+=64u){let v=f32(word[base+i])+f32(pos[pbase+i])+f32(typ[tbase+i]);xs[i]=v;s+=v;}red[lid.x]=s;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]+=red[lid.x+o];}workgroupBarrier();}let mean=red[0]/f32(N);workgroupBarrier();var sq=0.0;for(var i=lid.x;i<N;i+=64u){let d=xs[i]-mean;sq+=d*d;}red[lid.x]=sq;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]+=red[lid.x+o];}workgroupBarrier();}let variance=red[0]/f32(N);let inv=1.0/sqrt(variance+EPS);for(var i=lid.x;i<N;i+=64u){var y=(xs[i]-mean)*inv*f32(weight[i])+f32(bias[i]);if(MASKMUL==1u){y*=mask[row];}out[base+i]={{F}}(y);}}", v = "{{ENABLE}}override L:u32=128u;override H:u32=12u;override D:u32=64u;override SCALE:f32=0.125;override WINDOW:u32=0u;override ROWS:u32=128u;override KVH:u32=0u;override CAUSAL:u32=0u;@group(0)@binding(0)var<storage,read>qkv:array<vec4<{{F}}>>;@group(0)@binding(1)var<storage,read>mask:array<f32>;@group(0)@binding(2)var<storage,read>kinfo:array<u32>;@group(0)@binding(3)var<storage,read_write>ctx:array<vec4<{{F}}>>;var<workgroup>sa:array<vec4<{{F}}>,256>;var<workgroup>sw:array<vec4<{{F}}>,256>;var<workgroup>sp:array<f32,1024>;var<workgroup>sred:array<f32,128>;var<workgroup>keyFirst:u32;var<workgroup>keyLast:u32;const LOWEST=-3.40282346638528859812e38f;fn keepKey(il:u32,j:u32,kbase:u32)->bool{if(j>=L){return false;}if(CAUSAL>0u&&j>il){return false;}if(WINDOW>0u){let dist=select(il-j,j-il,j>il);if(dist>WINDOW){return false;}}return mask[kbase+j]>0.5;}fn rowMax8(v:f32,ry:u32,rx:u32)->f32{let rb=ry*8u;sred[rb+rx]=v;workgroupBarrier();for(var o=4u;o>0u;o>>=1u){if(rx<o){sred[rb+rx]=max(sred[rb+rx],sred[rb+rx+o]);}workgroupBarrier();}let r=sred[rb];workgroupBarrier();return r;}fn rowSum8(v:f32,ry:u32,rx:u32)->f32{let rb=ry*8u;sred[rb+rx]=v;workgroupBarrier();for(var o=4u;o>0u;o>>=1u){if(rx<o){sred[rb+rx]+=sred[rb+rx+o];}workgroupBarrier();}let r=sred[rb];workgroupBarrier();return r;}@compute@workgroup_size(8,16)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let h=wid.x;let row0=wid.y*32u;let tid=lid.y*8u+lid.x;let b=row0/L;let kbase=b*L;let D4=D/4u;let kvh=select(KVH,H,KVH==0u);let kh=h/(H/kvh);let row4=(H+2u*kvh)*D4;let qOff=h*D4;let kOff=(H+kh)*D4;let vOff=(H+kvh+kh)*D4;let rowA=row0+lid.y*2u;let rowB=rowA+1u;let ilA=rowA-kbase;let ilB=rowB-kbase;let liveA=rowA<ROWS&&mask[min(rowA,ROWS-1u)]>0.5;let liveB=rowB<ROWS&&mask[min(rowB,ROWS-1u)]>0.5;if(tid==0u){keyFirst=kinfo[2u*b];keyLast=kinfo[2u*b+1u];}let first=workgroupUniformLoad(&keyFirst);let last=workgroupUniformLoad(&keyLast);let minIl=row0-kbase;let maxIl=minIl+31u;var kStart=first;var kEnd=last;if(CAUSAL>0u){kEnd=min(kEnd,maxIl);}if(WINDOW>0u){if(minIl>WINDOW){kStart=max(kStart,minIl-WINDOW);}if(CAUSAL==0u){kEnd=min(kEnd,maxIl+WINDOW);}}let jStart=(kStart/32u)*32u;var mA=LOWEST;var lA=0.0;var mB=LOWEST;var lB=0.0;var oA:array<vec4<f32>,4>;var oB:array<vec4<f32>,4>;let pBaseA=(lid.y*2u)*32u;let pBaseB=pBaseA+32u;let kBaseCol=lid.x*4u;if(first<L&&kStart<=kEnd){for(var j0=jStart;j0<=kEnd;j0+=32u){var a0=0.0;var a1=0.0;var a2=0.0;var a3=0.0;var b0=0.0;var b1=0.0;var b2=0.0;var b3=0.0;for(var d0=0u;d0<D4;d0+=8u){for(var e=tid;e<256u;e+=128u){let r=e/8u;let dc=e%8u;let dd=d0+dc;let qr=row0+r;if(qr<ROWS&&dd<D4){sa[e]=qkv[qr*row4+qOff+dd];}else{sa[e]=vec4<{{F}}>(0.0);}let j=j0+r;if(j<L&&dd<D4){sw[e]=qkv[(kbase+j)*row4+kOff+dd];}else{sw[e]=vec4<{{F}}>(0.0);}}workgroupBarrier();let qaBase=(lid.y*2u)*8u;let qbBase=qaBase+8u;let k0Base=(kBaseCol+0u)*8u;let k1Base=(kBaseCol+1u)*8u;let k2Base=(kBaseCol+2u)*8u;let k3Base=(kBaseCol+3u)*8u;for(var k=0u;k<8u;k+=1u){let qa=vec4<f32>(sa[qaBase+k]);let qb=vec4<f32>(sa[qbBase+k]);let k0=vec4<f32>(sw[k0Base+k]);let k1=vec4<f32>(sw[k1Base+k]);let k2=vec4<f32>(sw[k2Base+k]);let k3=vec4<f32>(sw[k3Base+k]);a0+=dot(qa,k0);a1+=dot(qa,k1);a2+=dot(qa,k2);a3+=dot(qa,k3);b0+=dot(qb,k0);b1+=dot(qb,k1);b2+=dot(qb,k2);b3+=dot(qb,k3);}workgroupBarrier();}let jj0=j0+kBaseCol;let sA0=select(LOWEST,a0*SCALE,liveA&&keepKey(ilA,jj0+0u,kbase));let sA1=select(LOWEST,a1*SCALE,liveA&&keepKey(ilA,jj0+1u,kbase));let sA2=select(LOWEST,a2*SCALE,liveA&&keepKey(ilA,jj0+2u,kbase));let sA3=select(LOWEST,a3*SCALE,liveA&&keepKey(ilA,jj0+3u,kbase));let sB0=select(LOWEST,b0*SCALE,liveB&&keepKey(ilB,jj0+0u,kbase));let sB1=select(LOWEST,b1*SCALE,liveB&&keepKey(ilB,jj0+1u,kbase));let sB2=select(LOWEST,b2*SCALE,liveB&&keepKey(ilB,jj0+2u,kbase));let sB3=select(LOWEST,b3*SCALE,liveB&&keepKey(ilB,jj0+3u,kbase));let rMaxA=rowMax8(max(max(sA0,sA1),max(sA2,sA3)),lid.y,lid.x);let mNewA=max(mA,rMaxA);let hasTileA=liveA&&rMaxA>LOWEST;let pA0=select(0.0,exp(sA0-mNewA),hasTileA&&sA0>LOWEST);let pA1=select(0.0,exp(sA1-mNewA),hasTileA&&sA1>LOWEST);let pA2=select(0.0,exp(sA2-mNewA),hasTileA&&sA2>LOWEST);let pA3=select(0.0,exp(sA3-mNewA),hasTileA&&sA3>LOWEST);sp[pBaseA+kBaseCol+0u]=pA0;sp[pBaseA+kBaseCol+1u]=pA1;sp[pBaseA+kBaseCol+2u]=pA2;sp[pBaseA+kBaseCol+3u]=pA3;let tSumA=rowSum8(pA0+pA1+pA2+pA3,lid.y,lid.x);if(hasTileA){let alphaA=select(0.0,exp(mA-mNewA),mA>LOWEST);for(var s=0u;s<4u;s+=1u){oA[s]*=alphaA;}lA=lA*alphaA+tSumA;mA=mNewA;}let rMaxB=rowMax8(max(max(sB0,sB1),max(sB2,sB3)),lid.y,lid.x);let mNewB=max(mB,rMaxB);let hasTileB=liveB&&rMaxB>LOWEST;let pB0=select(0.0,exp(sB0-mNewB),hasTileB&&sB0>LOWEST);let pB1=select(0.0,exp(sB1-mNewB),hasTileB&&sB1>LOWEST);let pB2=select(0.0,exp(sB2-mNewB),hasTileB&&sB2>LOWEST);let pB3=select(0.0,exp(sB3-mNewB),hasTileB&&sB3>LOWEST);sp[pBaseB+kBaseCol+0u]=pB0;sp[pBaseB+kBaseCol+1u]=pB1;sp[pBaseB+kBaseCol+2u]=pB2;sp[pBaseB+kBaseCol+3u]=pB3;let tSumB=rowSum8(pB0+pB1+pB2+pB3,lid.y,lid.x);if(hasTileB){let alphaB=select(0.0,exp(mB-mNewB),mB>LOWEST);for(var s=0u;s<4u;s+=1u){oB[s]*=alphaB;}lB=lB*alphaB+tSumB;mB=mNewB;}workgroupBarrier();var slice=0u;for(var d0=0u;d0<D4;d0+=8u){for(var e=tid;e<256u;e+=128u){let r=e/8u;let dc=e%8u;let dd=d0+dc;let j=j0+r;let kj=kbase+j;if(j<L&&dd<D4&&mask[kj]>0.5){sw[e]=qkv[kj*row4+vOff+dd];}else{sw[e]=vec4<{{F}}>(0.0);}}workgroupBarrier();if(d0+lid.x<D4){var accA=vec4<f32>(0.0);var accB=vec4<f32>(0.0);for(var jj=0u;jj<32u;jj+=1u){let v=vec4<f32>(sw[jj*8u+lid.x]);accA+=sp[pBaseA+jj]*v;accB+=sp[pBaseB+jj]*v;}if(hasTileA){oA[slice]+=accA;}if(hasTileB){oB[slice]+=accB;}}workgroupBarrier();slice+=1u;}}}let invA=select(0.0,1.0/lA,liveA&&lA>0.0);let invB=select(0.0,1.0/lB,liveB&&lB>0.0);let outA=rowA*H*D4+h*D4;let outB=rowB*H*D4+h*D4;for(var s=0u;s<4u;s+=1u){let dd=s*8u+lid.x;if(dd<D4){if(rowA<ROWS){ctx[outA+dd]=vec4<{{F}}>(oA[s]*invA);}if(rowB<ROWS){ctx[outB+dd]=vec4<{{F}}>(oB[s]*invB);}}}}", y = "{{ENABLE}}override K:u32=16u;override D:u32=384u;override L:u32=128u;@group(0)@binding(0)var<storage,read>markers:array<u32>;@group(0)@binding(1)var<storage,read>x:array<{{F}}>;@group(0)@binding(2)var<storage,read_write>states:array<{{F}}>;@compute@workgroup_size(64)fn main(@builtin(local_invocation_id)lid:vec3<u32>){let total=arrayLength(&markers)/3u;for(var i=lid.x;i<total*D;i+=64u){let g=i/D;let b=g/K;let d=i-g*D;states[i]=x[(b*L+markers[b*3u*K+(g-b*K)])*D+d];}}", b = "{{ENABLE}}override I:u32=1152u;override ACT:u32=0u;@group(0)@binding(0)var<storage,read>mid:array<{{F}}>;@group(0)@binding(1)var<storage,read_write>gate:array<{{F}}>;fn gelu(v:f32)->f32{let u=v*0.7071067811865476;let t=1.0/(1.0+0.3275911*abs(u));let p=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;let e=1.0-p*exp(-u*u);return 0.5*v*(1.0+select(-e,e,v>=0.0));}fn silu(v:f32)->f32{return v/(1.0+exp(-v));}@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let row=wid.x;let base=row*2u*I;for(var j=lid.x;j<I;j+=64u){let x=f32(mid[base+j]);let g=select(gelu(x),silu(x),ACT==1u);gate[row*I+j]={{F}}(g*f32(mid[base+I+j]));}}", x = "{{ENABLE}}override N:u32=768u;override L:u32=128u;override KS:u32=3u;@group(0)@binding(0)var<storage,read>emb:array<{{F}}>;@group(0)@binding(1)var<storage,read>mask:array<f32>;@group(0)@binding(2)var<storage,read_write>out:array<{{F}}>;@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let row=wid.x;let seq=row/L;let i=i32(row%L);let pad=i32((KS-1u)/2u);for(var t=0u;t<KS;t+=1u){let j=i+i32(t)-pad;let srcRow=seq*L+u32(max(j,0));let ok=j>=0&&j<i32(L)&&mask[srcRow]!=0.0;let src=srcRow*N;for(var c=lid.x;c<N;c+=64u){var v={{F}}(0.0);if(ok){v=emb[src+c];}out[row*KS*N+t*N+c]=v;}}}", S = "{{ENABLE}}override N:u32=384u;override MODE:u32=0u;override EPS:f32=1e-7;@group(0)@binding(0)var<storage,read>a:array<{{F}}>;@group(0)@binding(1)var<storage,read>b:array<{{F}}>;@group(0)@binding(2)var<storage,read>weight:array<{{F}}>;@group(0)@binding(3)var<storage,read>bias:array<{{F}}>;@group(0)@binding(4)var<storage,read>mask:array<f32>;@group(0)@binding(5)var<storage,read_write>out:array<{{F}}>;var<workgroup>xs:array<f32,N>;var<workgroup>red:array<f32,64>;@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let row=wid.x;let base=row*N;var s=0.0;for(var i=lid.x;i<N;i+=64u){var v=f32(a[base+i]);if(MODE==2u){v+=f32(b[base+i]);}xs[i]=v;s+=v;}red[lid.x]=s;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]+=red[lid.x+o];}workgroupBarrier();}let mean=red[0]/f32(N);workgroupBarrier();var sq=0.0;for(var i=lid.x;i<N;i+=64u){let d=xs[i]-mean;sq+=d*d;}red[lid.x]=sq;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]+=red[lid.x+o];}workgroupBarrier();}let variance=red[0]/f32(N);let inv=1.0/sqrt(variance+EPS);for(var i=lid.x;i<N;i+=64u){var y=(xs[i]-mean)*inv*f32(weight[i])+f32(bias[i]);if(MODE==1u){y*=mask[row];}out[base+i]={{F}}(y);}}", ee = "{{ENABLE}}override K:u32=16u;override TEMP:f32=1.0;@group(0)@binding(0)var<storage,read>raw:array<{{F}}>;@group(0)@binding(1)var<storage,read>packed:array<u32>;@group(0)@binding(2)var<storage,read_write>logits:array<f32>;@compute@workgroup_size(64)fn main(@builtin(local_invocation_id)lid:vec3<u32>){let total=arrayLength(&packed)/3u;for(var k=lid.x;k<total;k+=64u){let b=k/K;let m=bitcast<f32>(packed[b*3u*K+K+(k-b*K)]);logits[k]=select(-1e4,f32(raw[k])/TEMP,m>0.5);}}", te = "{{ENABLE}}override M:u32=1u;override N:u32=1u;override K:u32=1u;override ACT:u32=0u;@group(0)@binding(0)var<storage,read>a:array<{{F}}>;{{WDECLS}}@group(0)@binding(2)var<storage,read>bias:array<{{F}}>;@group(0)@binding(3)var<storage,read_write>c:array<{{F}}>;{{WSDECL}}var<workgroup>ta:array<f32,256>;var<workgroup>tw:array<f32,256>;fn activate(v:f32)->f32{if(ACT==1u){return max(v,0.0);}if(ACT==2u){let u=v*0.7071067811865476;let t=1.0/(1.0+0.3275911*abs(u));let p=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;let e=1.0-p*exp(-u*u);return 0.5*v*(1.0+select(-e,e,v>=0.0));}if(ACT==3u){return tanh(v);}if(ACT==4u){return v/(1.0+exp(-v));}return v;}@compute@workgroup_size(16,16)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let row=wid.y*16u+lid.y;let col=wid.x*16u+lid.x;var acc=0.0;for(var t=0u;t<K;t+=16u){let ai=t+lid.x;let wi=t+lid.y;ta[lid.y*16u+lid.x]=select(0.0,f32(a[row*K+ai]),row<M&&ai<K);tw[lid.y*16u+lid.x]=select(0.0,{{WLOADS}},col<N&&wi<K);workgroupBarrier();for(var k=0u;k<16u;k+=1u){acc+=ta[lid.y*16u+k]*tw[k*16u+lid.x];}workgroupBarrier();}if(row<M&&col<N){c[row*N+col]={{F}}(activate(acc+f32(bias[col])));}}", ne = "{{ENABLE}}override L:u32=128u;override H:u32=6u;override D:u32=64u;override SCALE:f32=0.125;override WINDOW:u32=0u;override KVH:u32=0u;override CAUSAL:u32=0u;@group(0)@binding(0)var<storage,read>qkv:array<{{F}}>;@group(0)@binding(1)var<storage,read>mask:array<f32>;@group(0)@binding(2)var<storage,read_write>ctx:array<{{F}}>;var<workgroup>scores:array<f32,L>;var<workgroup>red:array<f32,64>;const LOWEST=-3.40282346638528859812e38f;fn keep(il:u32,j:u32,kbase:u32)->bool{if(CAUSAL>0u&&j>il){return false;}var k=mask[kbase+j]>0.5;if(WINDOW>0u){let dist=select(il-j,j-il,j>il);k=k&&dist<=WINDOW;}return k;}@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let h=wid.x;let i=wid.y;let b=i/L;let il=i-b*L;let kbase=b*L;let hd=H*D;let kvh=select(KVH,H,KVH==0u);let kh=h/(H/kvh);let rowD=(H+2u*kvh)*D;let qb=i*rowD+h*D;var qreg:array<f32,64>;for(var d=0u;d<D;d+=1u){qreg[d]=f32(qkv[qb+d]);}if(mask[i]<=0.5){for(var d=lid.x;d<D;d+=64u){ctx[i*hd+h*D+d]={{F}}(0.0);}return;}for(var j=lid.x;j<L;j+=64u){if(!keep(il,j,kbase)){scores[j]=0.0;continue;}var s=0.0;let kb=(kbase+j)*rowD+(H+kh)*D;for(var d=0u;d+3u<D;d+=4u){s+=qreg[d]*f32(qkv[kb+d])+qreg[d+1u]*f32(qkv[kb+d+1u])+qreg[d+2u]*f32(qkv[kb+d+2u])+qreg[d+3u]*f32(qkv[kb+d+3u]);}for(var d=D-D%4u;d<D;d+=1u){s+=qreg[d]*f32(qkv[kb+d]);}scores[j]=s*SCALE;}workgroupBarrier();var m=LOWEST;for(var j=lid.x;j<L;j+=64u){if(keep(il,j,kbase)){m=max(m,scores[j]);}}red[lid.x]=m;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]=max(red[lid.x],red[lid.x+o]);}workgroupBarrier();}let mx=red[0];workgroupBarrier();var sum=0.0;for(var j=lid.x;j<L;j+=64u){var e=0.0;if(keep(il,j,kbase)){e=exp(scores[j]-mx);}scores[j]=e;sum+=e;}red[lid.x]=sum;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]+=red[lid.x+o];}workgroupBarrier();}let invTotal=select(0.0,1.0/red[0],red[0]>0.0);workgroupBarrier();for(var d=lid.x;d<D;d+=64u){let vb=(H+kvh+kh)*D+d;var acc0=0.0;var acc1=0.0;var acc2=0.0;var acc3=0.0;for(var j=0u;j+3u<L;j+=4u){let s0=scores[j];let s1=scores[j+1u];let s2=scores[j+2u];let s3=scores[j+3u];if(s0!=0.0){acc0+=s0*f32(qkv[(kbase+j+0u)*rowD+vb]);}if(s1!=0.0){acc1+=s1*f32(qkv[(kbase+j+1u)*rowD+vb]);}if(s2!=0.0){acc2+=s2*f32(qkv[(kbase+j+2u)*rowD+vb]);}if(s3!=0.0){acc3+=s3*f32(qkv[(kbase+j+3u)*rowD+vb]);}}for(var j=L-L%4u;j<L;j+=1u){let s0=scores[j];if(s0!=0.0){acc0+=s0*f32(qkv[(kbase+j)*rowD+vb]);}}var acc=(acc0+acc1+acc2+acc3)*invTotal;ctx[i*hd+h*D+d]={{F}}(acc);}}", re = "{{ENABLE}}override L:u32=128u;override H:u32=6u;override D:u32=64u;override SCALE:f32=0.125;override WINDOW:u32=0u;override ROWS:u32=128u;override KVH:u32=0u;override CAUSAL:u32=0u;@group(0)@binding(0)var<storage,read>qkv:array<vec4<{{F}}>>;@group(0)@binding(1)var<storage,read>mask:array<f32>;@group(0)@binding(2)var<storage,read_write>ctx:array<vec4<{{F}}>>;var<workgroup>sk:array<vec4<{{F}}>,512>;var<workgroup>sv:array<vec4<{{F}}>,512>;@compute@workgroup_size(32)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let h=wid.x;let i=wid.y*32u+lid.x;let b=(wid.y*32u)/L;let il=i-b*L;let kbase=b*L;let D4=D/4u;let hd4=H*D4;let kvh=select(KVH,H,KVH==0u);let kh=h/(H/kvh);let row4=(H+2u*kvh)*D4;let live=i<ROWS&&mask[min(i,ROWS-1u)]>0.5;var q:array<vec4<f32>,16>;var o:array<vec4<f32>,16>;if(live){for(var d=0u;d<D4;d+=1u){q[d]=vec4<f32>(qkv[i*row4+h*D4+d])*SCALE;}}var m=-3.40282346638528859812e38f;var l=0.0;for(var j0=0u;j0<L;j0+=32u){for(var e=lid.x;e<32u*D4;e+=32u){let kj=kbase+j0+e/D4;let d=e%D4;sk[e]=qkv[kj*row4+(H+kh)*D4+d];sv[e]=qkv[kj*row4+(H+kvh+kh)*D4+d];}workgroupBarrier();if(live){for(var jj=0u;jj<32u;jj+=1u){let j=j0+jj;var skip=mask[kbase+j]<=0.5;if(CAUSAL>0u&&j>il){skip=true;}if(WINDOW>0u){let dist=select(il-j,j-il,j>il);skip=skip||dist>WINDOW;}if(skip){continue;}var s=0.0;for(var d=0u;d<D4;d+=1u){s+=dot(q[d],vec4<f32>(sk[jj*D4+d]));}if(s>m){let c=exp(m-s);l*=c;for(var d=0u;d<D4;d+=1u){o[d]*=c;}m=s;}let p=exp(s-m);l+=p;for(var d=0u;d<D4;d+=1u){o[d]+=p*vec4<f32>(sv[jj*D4+d]);}}}workgroupBarrier();}if(i<ROWS){let inv=select(0.0,1.0/l,live);for(var d=0u;d<D4;d+=1u){ctx[i*hd4+h*D4+d]=vec4<{{F}}>(o[d]*inv);}}}", C = "{{ENABLE}}override M:u32=1u;override N:u32=1u;override K:u32=32u;override ACT:u32=0u;@group(0)@binding(0)var<storage,read>a:array<vec4<{{F}}>>;{{WDECL}}@group(0)@binding(2)var<storage,read>bias:array<{{F}}>;@group(0)@binding(3)var<storage,read_write>c:array<{{F}}>;{{WSDECL}}var<workgroup>sa:array<vec4<{{F}}>,256>;var<workgroup>sw:array<vec4<{{F}}>,512>;fn activate(v:f32)->f32{if(ACT==1u){return max(v,0.0);}if(ACT==2u){let u=v*0.7071067811865476;let t=1.0/(1.0+0.3275911*abs(u));let p=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;let e=1.0-p*exp(-u*u);return 0.5*v*(1.0+select(-e,e,v>=0.0));}if(ACT==3u){return tanh(v);}if(ACT==4u){return v/(1.0+exp(-v));}return v;}@compute@workgroup_size(16,8)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let tid=lid.y*16u+lid.x;let row0=wid.y*32u;let col0=wid.x*64u;let tileRow=lid.y*4u;let K4=K/4u;var acc:array<vec4<f32>,4>;for(var t4=0u;t4<K4;t4+=8u){for(var run=tid;run<256u;run+=128u){let ar=row0+run/8u;sa[run]=select(vec4<{{F}}>(0.0),a[ar*K4+t4+run%8u],ar<M);}for(var g=tid;g<128u;g+=128u){let ng=g/8u;let kv=g%8u;var m:array<vec4<{{F}}>,4>;for(var q=0u;q<4u;q+=1u){let wr=col0+ng*4u+q;m[q]=select(vec4<{{F}}>(0.0),{{WLOAD}},wr<N);}for(var e=0u;e<4u;e+=1u){sw[(kv*4u+e)*16u+ng]=vec4<{{F}}>(m[0][e],m[1][e],m[2][e],m[3][e]);}}workgroupBarrier();for(var k4=0u;k4<8u;k4+=1u){let b0=vec4<f32>(sw[(k4*4u)*16u+lid.x]);let b1=vec4<f32>(sw[(k4*4u+1u)*16u+lid.x]);let b2=vec4<f32>(sw[(k4*4u+2u)*16u+lid.x]);let b3=vec4<f32>(sw[(k4*4u+3u)*16u+lid.x]);for(var i=0u;i<4u;i+=1u){let av=vec4<f32>(sa[(tileRow+i)*8u+k4]);acc[i]=b0*av.x+acc[i];acc[i]=b1*av.y+acc[i];acc[i]=b2*av.z+acc[i];acc[i]=b3*av.w+acc[i];}}workgroupBarrier();}let col=col0+lid.x*4u;for(var i=0u;i<4u;i+=1u){let row=row0+tileRow+i;if(row>=M){continue;}for(var j=0u;j<4u;j+=1u){if(col+j<N){c[row*N+col+j]={{F}}(activate(acc[i][j]+f32(bias[col+j])));}}}}", w = "{{ENABLE}}override M:u32=1u;override N:u32=1u;override K:u32=32u;override ACT:u32=0u;@group(0)@binding(0)var<storage,read>a:array<vec4<{{F}}>>;{{WDECL}}@group(0)@binding(2)var<storage,read>bias:array<{{F}}>;@group(0)@binding(3)var<storage,read_write>c:array<{{F}}>;{{WSDECL}}var<workgroup>sa:array<vec4<{{F}}>,128>;var<workgroup>sw:array<vec4<{{F}}>,256>;fn activate(v:f32)->f32{if(ACT==1u){return max(v,0.0);}if(ACT==2u){let u=v*0.7071067811865476;let t=1.0/(1.0+0.3275911*abs(u));let p=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;let e=1.0-p*exp(-u*u);return 0.5*v*(1.0+select(-e,e,v>=0.0));}if(ACT==3u){return tanh(v);}if(ACT==4u){return v/(1.0+exp(-v));}return v;}@compute@workgroup_size(8,8)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let tid=lid.y*8u+lid.x;let row0=wid.y*16u;let col0=wid.x*32u;let tileRow=lid.y*2u;let K4=K/4u;var acc:array<vec4<f32>,2>;for(var t4=0u;t4<K4;t4+=8u){for(var run=tid;run<128u;run+=64u){let ar=row0+run/8u;sa[run]=select(vec4<{{F}}>(0.0),a[ar*K4+t4+run%8u],ar<M);}for(var g=tid;g<64u;g+=64u){let ng=g/8u;let kv=g%8u;var m:array<vec4<{{F}}>,4>;for(var q=0u;q<4u;q+=1u){let wr=col0+ng*4u+q;m[q]=select(vec4<{{F}}>(0.0),{{WLOAD}},wr<N);}for(var e=0u;e<4u;e+=1u){sw[(kv*4u+e)*8u+ng]=vec4<{{F}}>(m[0][e],m[1][e],m[2][e],m[3][e]);}}workgroupBarrier();for(var k4=0u;k4<8u;k4+=1u){let b0=vec4<f32>(sw[(k4*4u)*8u+lid.x]);let b1=vec4<f32>(sw[(k4*4u+1u)*8u+lid.x]);let b2=vec4<f32>(sw[(k4*4u+2u)*8u+lid.x]);let b3=vec4<f32>(sw[(k4*4u+3u)*8u+lid.x]);for(var i=0u;i<2u;i+=1u){let av=vec4<f32>(sa[(tileRow+i)*8u+k4]);acc[i]=b0*av.x+acc[i];acc[i]=b1*av.y+acc[i];acc[i]=b2*av.z+acc[i];acc[i]=b3*av.w+acc[i];}}workgroupBarrier();}let col=col0+lid.x*4u;for(var i=0u;i<2u;i+=1u){let row=row0+tileRow+i;if(row>=M){continue;}for(var j=0u;j<4u;j+=1u){if(col+j<N){c[row*N+col+j]={{F}}(activate(acc[i][j]+f32(bias[col+j])));}}}}", ie = "{{ENABLE}}override M:u32=1u;override N:u32=1u;override K:u32=32u;override ACT:u32=0u;@group(0)@binding(0)var<storage,read>a:array<vec4<{{F}}>>;{{WDECL}}@group(0)@binding(2)var<storage,read>bias:array<{{F}}>;@group(0)@binding(3)var<storage,read_write>c:array<{{F}}>;{{WSDECL}}var<workgroup>sa:array<vec4<{{F}}>,64>;var<workgroup>sw:array<vec4<{{F}}>,256>;fn activate(v:f32)->f32{if(ACT==1u){return max(v,0.0);}if(ACT==2u){let u=v*0.7071067811865476;let t=1.0/(1.0+0.3275911*abs(u));let p=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;let e=1.0-p*exp(-u*u);return 0.5*v*(1.0+select(-e,e,v>=0.0));}if(ACT==3u){return tanh(v);}if(ACT==4u){return v/(1.0+exp(-v));}return v;}@compute@workgroup_size(8,8)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let tid=lid.y*8u+lid.x;let row0=wid.y*8u;let col0=wid.x*32u;let tileRow=lid.y*1u;let K4=K/4u;var acc:array<vec4<f32>,1>;for(var t4=0u;t4<K4;t4+=8u){for(var run=tid;run<64u;run+=64u){let ar=row0+run/8u;sa[run]=select(vec4<{{F}}>(0.0),a[ar*K4+t4+run%8u],ar<M);}for(var g=tid;g<64u;g+=64u){let ng=g/8u;let kv=g%8u;var m:array<vec4<{{F}}>,4>;for(var q=0u;q<4u;q+=1u){let wr=col0+ng*4u+q;m[q]=select(vec4<{{F}}>(0.0),{{WLOAD}},wr<N);}for(var e=0u;e<4u;e+=1u){sw[(kv*4u+e)*8u+ng]=vec4<{{F}}>(m[0][e],m[1][e],m[2][e],m[3][e]);}}workgroupBarrier();for(var k4=0u;k4<8u;k4+=1u){let b0=vec4<f32>(sw[(k4*4u)*8u+lid.x]);let b1=vec4<f32>(sw[(k4*4u+1u)*8u+lid.x]);let b2=vec4<f32>(sw[(k4*4u+2u)*8u+lid.x]);let b3=vec4<f32>(sw[(k4*4u+3u)*8u+lid.x]);for(var i=0u;i<1u;i+=1u){let av=vec4<f32>(sa[(tileRow+i)*8u+k4]);acc[i]=b0*av.x+acc[i];acc[i]=b1*av.y+acc[i];acc[i]=b2*av.z+acc[i];acc[i]=b3*av.w+acc[i];}}workgroupBarrier();}let col=col0+lid.x*4u;for(var i=0u;i<1u;i+=1u){let row=row0+tileRow+i;if(row>=M){continue;}for(var j=0u;j<4u;j+=1u){if(col+j<N){c[row*N+col+j]={{F}}(activate(acc[i][j]+f32(bias[col+j])));}}}}", T = "{{ENABLE}}override M:u32=1u;override N:u32=1u;override K:u32=32u;override ACT:u32=0u;@group(0)@binding(0)var<storage,read>a:array<vec4<{{F}}>>;{{WDECL}}@group(0)@binding(2)var<storage,read>bias:array<{{F}}>;@group(0)@binding(3)var<storage,read_write>c:array<{{F}}>;{{WSDECL}}var<workgroup>red:array<f32,128>;fn activate(v:f32)->f32{if(ACT==1u){return max(v,0.0);}if(ACT==2u){let u=v*0.7071067811865476;let t=1.0/(1.0+0.3275911*abs(u));let p=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;let e=1.0-p*exp(-u*u);return 0.5*v*(1.0+select(-e,e,v>=0.0));}if(ACT==3u){return tanh(v);}if(ACT==4u){return v/(1.0+exp(-v));}return v;}fn redRow32(lane:u32,row:u32,val:f32)->f32{let base=row*32u;red[base+lane]=val;workgroupBarrier();for(var s=16u;s>0u;s>>=1u){if(lane<s){red[base+lane]+=red[base+lane+s];}workgroupBarrier();}return red[base];}@compute@workgroup_size(32,4)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let lane=lid.x;let n=wid.x*4u+lid.y;let valid=n<N;let K4=K/4u;let K8=K/8u;let G=K/32u;var acc:array<f32,8>;if(valid){{{VECBODY}}}for(var r=0u;r<M;r+=1u){let s=redRow32(lane,lid.y,acc[r]);if(valid&&lane==0u){c[r*N+n]={{F}}(activate(s+f32(bias[n])));}}}", E = "{{ENABLE}}override L:u32=128u;override N:u32=384u;override MODE:u32=0u;@group(0)@binding(0)var<storage,read>x:array<{{F}}>;@group(0)@binding(1)var<storage,read>mask:array<f32>;@group(0)@binding(2)var<storage,read_write>out:array<{{F}}>;@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let d=wid.x*64u+lid.x;let b=wid.y;if(d>=N){return;}let rbase=b*L;if(MODE==0u){var acc=0.0;var cnt=0.0;for(var i=0u;i<L;i+=1u){let m=mask[rbase+i];if(m!=0.0){acc+=m*f32(x[(rbase+i)*N+d]);cnt+=m;}}out[b*N+d]={{F}}(acc/max(cnt,1e-9));}else if(MODE==2u){var lastIdx=0u;var found=false;for(var i=0u;i<L;i+=1u){if(mask[rbase+i]>0.5){lastIdx=i;found=true;}}out[b*N+d]=select({{F}}(0.0),x[(rbase+lastIdx)*N+d],found);}else{var best=0.0;var found=false;for(var i=0u;i<L;i+=1u){if(mask[rbase+i]>0.5){let v=f32(x[(rbase+i)*N+d]);best=select(v,max(best,v),found);found=true;}}out[b*N+d]={{F}}(best);}}", D = "{{ENABLE}}override H:u32=16u;override KVH:u32=0u;override D:u32=128u;override EPS:f32=1e-6;@group(0)@binding(0)var<storage,read_write>qkv:array<{{F}}>;@group(0)@binding(1)var<storage,read>qW:array<{{F}}>;@group(0)@binding(2)var<storage,read>kW:array<{{F}}>;var<workgroup>red:array<f32,64>;@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let tid=lid.x;let kvh=select(KVH,H,KVH==0u);let isK=wid.y>=H;let h=select(wid.y,wid.y-H,isK);let rowD=(H+2u*kvh)*D;let base=wid.x*rowD+select(h,H+h,isK)*D;var sq=0.0;for(var d=tid;d<D;d+=64u){let v=f32(qkv[base+d]);sq+=v*v;}red[tid]=sq;workgroupBarrier();for(var s=32u;s>0u;s>>=1u){if(tid<s){red[tid]+=red[tid+s];}workgroupBarrier();}let inv=inverseSqrt(red[0]/f32(D)+EPS);for(var d=tid;d<D;d+=64u){let w=select(f32(qW[d]),f32(kW[d]),isK);qkv[base+d]={{F}}(f32(qkv[base+d])*inv*w);}}", O = "{{ENABLE}}override N:u32=384u;override MODE:u32=0u;override EPS:f32=1e-6;@group(0)@binding(0)var<storage,read>a:array<{{F}}>;@group(0)@binding(1)var<storage,read>b:array<{{F}}>;@group(0)@binding(2)var<storage,read>weight:array<{{F}}>;@group(0)@binding(3)var<storage,read>mask:array<f32>;@group(0)@binding(4)var<storage,read_write>out:array<{{F}}>;var<workgroup>xs:array<f32,N>;var<workgroup>red:array<f32,64>;@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let row=wid.x;let base=row*N;var sq=0.0;for(var i=lid.x;i<N;i+=64u){var v=f32(a[base+i]);if(MODE==2u){v+=f32(b[base+i]);}xs[i]=v;sq+=v*v;}red[lid.x]=sq;workgroupBarrier();for(var o=32u;o>0u;o>>=1u){if(lid.x<o){red[lid.x]+=red[lid.x+o];}workgroupBarrier();}let inv=1.0/sqrt(red[0]/f32(N)+EPS);for(var i=lid.x;i<N;i+=64u){var y=xs[i]*inv*f32(weight[i]);if(MODE==1u){y*=mask[row];}out[base+i]={{F}}(y);}}", k = "{{ENABLE}}override L:u32=128u;override H:u32=6u;override D:u32=64u;override KVH:u32=0u;@group(0)@binding(0)var<storage,read_write>qkv:array<{{F}}>;@group(0)@binding(1)var<storage,read>cossin:array<f32>;@compute@workgroup_size(32)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_id)lid:vec3<u32>,){let i=wid.x;let il=i-(i/L)*L;let kvh=select(KVH,H,KVH==0u);let isK=wid.y>=H;let h=select(wid.y,wid.y-H,isK);let rowD=(H+2u*kvh)*D;let base=i*rowD+select(h,H+h,isK)*D;let half=D/2u;let d=lid.x;if(d>=half){return;}for(var di=d;di<half;di+=32u){let a=f32(qkv[base+di]);let b=f32(qkv[base+di+half]);let c=cossin[il*2u*D+di];let s=cossin[il*2u*D+D+di];qkv[base+di]={{F}}(a*c-b*s);qkv[base+di+half]={{F}}(b*c+a*s);}}", A = {
	WDECL: "@group(0) @binding(1) var<storage, read> w: array<vec4<{{F}}>>;",
	WDECLS: "@group(0) @binding(1) var<storage, read> w: array<{{F}}>;",
	WLOAD: "w[wr * K4 + t4 + kv]",
	WLOADS: "f32(w[col * K + wi])",
	WSDECL: "",
	VECBODY: "for(var wi=lane;wi<K8;wi+=32u){let k0=wi*2u;let w0=vec4<f32>(w[n*K4+k0]);let w1=vec4<f32>(w[n*K4+k0+1u]);for(var r=0u;r<M;r+=1u){acc[r]+=dot(vec4<f32>(a[r*K4+k0]),w0)+dot(vec4<f32>(a[r*K4+k0+1u]),w1);}}"
};
function j(e, t) {
	return e.replace(/\{\{([A-Z]+)\}\}/g, (e, t) => A[t] ?? e).replace("{{ENABLE}}", t ? "enable f16;\n" : "").replaceAll("{{F}}", t ? "f16" : "f32");
}
var M = {
	add: u,
	attention: d,
	attpv: f,
	attrel: p,
	attscore: m,
	attsoftmax: h,
	attsoftrel: g,
	embln: _,
	flash2: v,
	gather: y,
	geglu: b,
	im2col: x,
	layernorm: S,
	masklogits: ee,
	matmul: te,
	mbattention: ne,
	mbflash: re,
	mmtile: C,
	mmtile16: w,
	mmtile8: ie,
	mmvec: T,
	pool: E,
	qknorm: D,
	rmsnorm: O,
	rope: k
}, ae = {
	add: () => 0,
	attention: (e) => 4 * e + 256,
	attpv: () => 8200,
	attrel: () => 12292,
	attscore: () => 12292,
	attsoftmax: () => 256,
	attsoftrel: () => 256,
	embln: (e, t) => 4 * t.N + 256,
	flash2: () => 12808,
	gather: () => 0,
	geglu: () => 0,
	im2col: () => 0,
	layernorm: (e, t) => 4 * t.N + 256,
	masklogits: () => 0,
	matmul: () => 2048,
	mbattention: (e) => 4 * e + 256,
	mbflash: () => 16384,
	mmtile: () => 12288,
	mmtile16: () => 6144,
	mmtile8: () => 5120,
	mmvec: () => 512,
	pool: () => 0,
	qknorm: () => 256,
	rmsnorm: (e, t) => 4 * t.N + 256,
	rope: () => 0
}, N = (e, t) => e === "rows" ? t : e === "rows8" ? Math.ceil(t / 8) : e === "rows16" ? Math.ceil(t / 16) : e === "rows32" ? Math.ceil(t / 32) : e;
function P(e, t, n, r = {}) {
	let a = t.maxStorageBufferBindingSize ?? i.maxStorageBufferBindingSize, o = t.maxBufferSize ?? i.maxBufferSize, s = t.maxComputeWorkgroupsPerDimension ?? i.maxComputeWorkgroupsPerDimension, c = t.maxComputeWorkgroupStorageSize ?? i.maxComputeWorkgroupStorageSize, l = t.maxStorageBuffersPerShaderStage ?? i.maxStorageBuffersPerShaderStage, u = `bucket L${e.length} B${e.batch}`, d = [], f = (e, t, n, r) => {
		t > r && d.push(`${u}: ${e} needs ${t}, ${n} is ${r}`);
	}, p = e.segments.flatMap((e) => [...e.captureOps ?? [], ...e.ops].map((t) => ({
		op: t,
		at: `${e.prefix}${t.name}`
	})));
	!r.batchOnly && (!Number.isInteger(e.length) || e.length <= 0) && d.push(`${u}: the length must be a positive integer`), (!Number.isInteger(e.batch) || e.batch <= 0) && d.push(`${u}: the batch must be a positive integer`);
	let m = e.f16 ? 2 : 4, h = e.length * e.batch * e.embeddingSize * m;
	h % 4 != 0 && d.push(`${u}: the word row upload of ${h} B is not a multiple of 4 (writeBuffer needs it)`);
	for (let t of e.buffers) f(`buffer ${t.id}`, t.bytes, "maxStorageBufferBindingSize", a), f(`buffer ${t.id}`, t.bytes, "maxBufferSize", o);
	f("the output staging buffer", e.output.bytes, "maxBufferSize", o);
	let g = e.length * e.batch;
	for (let { op: t, at: n } of p) {
		for (let e of t.dispatch) f(`dispatch ${n}`, N(e, g), "maxComputeWorkgroupsPerDimension", s);
		for (let e of t.alts ?? []) for (let t of e.dispatch) f(`dispatch ${n} (${e.kernel})`, N(t, g), "maxComputeWorkgroupsPerDimension", s);
		r.batchOnly || (f(`op ${n}`, t.bind.length, "maxStorageBuffersPerShaderStage", l), f(`workgroup memory of ${n} (${t.kernel})`, ae[t.kernel](e.length, t.constants), "maxComputeWorkgroupStorageSize", c));
	}
	if (n && !r.batchOnly) {
		let e = /* @__PURE__ */ new Set();
		for (let { op: t } of p) for (let r of t.bind) {
			if (!r.startsWith("w:") || e.has(r)) continue;
			e.add(r);
			let t = n(r.slice(2));
			t !== void 0 && f(`weight ${r.slice(2)}`, t, "maxStorageBufferBindingSize", a);
		}
	}
	return [...new Set(d)];
}
function F(e, t, n) {
	let r = P(e, t, n);
	if (r.length) throw Error(r.join("; "));
}
function I(e, n, r) {
	for (let i of [...t].reverse()) {
		if (i === 1 || i > r) continue;
		let t = e(i);
		if (P(t, n, void 0, { batchOnly: !0 }).length === 0) return t;
	}
}
//#endregion
//#region src/kernels/subgroups.ts
var L = /red\[lid\.x\]\s*=\s*(\w+);\s*workgroupBarrier\(\);\s*for\s*\(\s*var o\s*=\s*32u;\s*o\s*>\s*0u;\s*o\s*>>=\s*1u\s*\)\s*\{\s*if\s*\(\s*lid\.x\s*<\s*o\s*\)\s*\{\s*red\[lid\.x\]\s*\+=\s*red\[lid\.x\s*\+\s*o\];\s*\}\s*workgroupBarrier\(\);\s*\}/g, R = /fn rowMax8\([^)]*\)\s*->\s*f32\s*\{[\s\S]*?return r;\s*\}/, z = /fn rowSum8\([^)]*\)\s*->\s*f32\s*\{[\s\S]*?return r;\s*\}/, B = /fn redRow32\([^)]*\)\s*->\s*f32\s*\{[\s\S]*?return red\[base\];\s*\}/, V = "fn redRow32(lane:u32,row:u32,val:f32)->f32{return subgroupAdd(val);}", H = "fn redSum64(v:f32,tid:u32,lane:u32)->f32{let sg=subgroupAdd(v);if(lane==0u){red[tid>>5u]=sg;}workgroupBarrier();let t=red[0]+red[1];workgroupBarrier();return t;}", U = "fn rowMax8(v:f32,ry:u32,rx:u32)->f32{var x=v;x=max(x,subgroupShuffleXor(x,4u));x=max(x,subgroupShuffleXor(x,2u));x=max(x,subgroupShuffleXor(x,1u));return x;}", W = "fn rowSum8(v:f32,ry:u32,rx:u32)->f32{var x=v;x+=subgroupShuffleXor(x,4u);x+=subgroupShuffleXor(x,2u);x+=subgroupShuffleXor(x,1u);return x;}";
function G(e) {
	return e.includes("enable subgroups;") ? e : e.startsWith("enable f16;\n") ? `enable f16;\nenable subgroups;\n${e.slice(12)}` : e.startsWith("enable f16;") ? `enable f16;enable subgroups;${e.slice(11)}` : `enable subgroups;\n${e}`;
}
function K(e, t) {
	if (e === "mmvec") return B.test(t) ? G(t.replace(B, V)) : t;
	if (e === "flash2") return !R.test(t) || !z.test(t) ? t : G(t.replace(R, U).replace(z, W));
	if (e === "layernorm" || e === "rmsnorm") {
		if (!L.test(t)) return t;
		L.lastIndex = 0;
		let e = G(t);
		e = e.replace(/@compute/, `${H}\n@compute`), e = e.replace(/@builtin\(local_invocation_id\)\s*lid:\s*vec3<u32>/, "@builtin(local_invocation_id) lid:vec3<u32>,@builtin(subgroup_invocation_id) sg_lane:u32");
		let n = 0;
		e = e.replace(L, (e, t) => (n += 1, `let _rt${n}=redSum64(${t},lid.x,sg_lane);`));
		let r = e.indexOf("@compute"), i = e.slice(0, r), a = 0;
		return i + e.slice(r).replace(/red\[0\]/g, () => (a += 1, `_rt${a}`));
	}
	return t;
}
//#endregion
//#region src/plan/arena.ts
var q = {
	storage: 0,
	rw: 1,
	rwSrc: 2,
	logits: 3
};
function oe(e, t) {
	return q[t] > q[e] ? t : e;
}
function se(e) {
	return e === "add" || e === "rope" || e === "attsoftmax" || e === "attsoftrel";
}
function ce(e, t) {
	return Math.max(e.start, t.start) <= Math.min(e.end, t.end);
}
function le(e) {
	let t = /* @__PURE__ */ new Set(), n = (e) => {
		e && !e.startsWith("w:") && t.add(e);
	};
	for (let t of Object.values(e.inputs)) n(t);
	n("kinfo"), n("dummy"), n(e.output.buffer), n(e.rowSelect?.dst), n(e.rowSelect?.table);
	for (let t of e.buffers) t.init !== void 0 && n(t.id);
	for (let t of e.segments) {
		for (let e of t.capture ?? []) n(e.buffer);
		for (let e of t.captureOps ?? []) for (let t of e.bind) n(t);
	}
	return t;
}
function ue(e, t, n) {
	let i = /* @__PURE__ */ new Map();
	for (let e of t) i.set(e.id, e);
	let a = new Set(n), o = /* @__PURE__ */ new Map(), s = /* @__PURE__ */ new Map(), c = /* @__PURE__ */ new Set();
	for (let t = 0; t < e.length; t += 1) {
		let n = e[t], l = new Set(r(n.kernel, n.bind.length, !!(n.q8 || n.q4))), u = se(n.kernel), d = [], f = [];
		for (let e = 0; e < n.bind.length; e += 1) {
			let t = n.bind[e];
			!t.startsWith("w:") && i.has(t) && (c.add(t), l.has(e) ? u ? d.push(t) : f.push(t) : d.push(t));
		}
		for (let e of d) {
			let n = s.get(e);
			n ? n.end = t : a.add(e);
		}
		for (let e of f) {
			let n = {
				start: t,
				end: t
			}, r = o.get(e);
			r || (r = [], o.set(e, r)), r.push(n), s.set(e, n);
		}
	}
	for (let e of t) (!c.has(e.id) || !o.has(e.id)) && a.add(e.id);
	let l = {}, u = [], d = [];
	for (let e of t) a.has(e.id) ? (u.push({
		id: e.id,
		bytes: e.bytes,
		usage: e.usage,
		members: [e.id]
	}), l[e.id] = e.id) : d.push(e);
	let f = (e, t) => {
		let n = o.get(e), r = o.get(t);
		if (!n || !r) return !0;
		for (let e of n) for (let t of r) if (ce(e, t)) return !0;
		return !1;
	};
	d.sort((e, t) => {
		if (t.bytes !== e.bytes) return t.bytes - e.bytes;
		let n = o.get(e.id)[0].start, r = o.get(t.id)[0].start;
		return n === r ? e.id < t.id ? -1 : +(e.id > t.id) : n - r;
	});
	let p = [];
	for (let e of d) {
		let t = -1, n = Infinity, r = -1, i = -1;
		for (let a = 0; a < p.length; a += 1) {
			let o = p[a];
			o.members.some((t) => f(e.id, t)) || (o.bytes >= e.bytes ? o.bytes < n && (n = o.bytes, t = a) : o.bytes > i && (i = o.bytes, r = a));
		}
		let a = t >= 0 ? t : r;
		if (a >= 0) {
			let t = p[a];
			t.members.push(e.id), e.bytes > t.bytes && (t.bytes = e.bytes), t.usage = oe(t.usage, e.usage), l[e.id] = t.id;
		} else {
			let t = `arena#${p.length}`;
			p.push({
				id: t,
				bytes: e.bytes,
				usage: e.usage,
				members: [e.id]
			}), l[e.id] = t;
		}
	}
	let m = [...u, ...p];
	return {
		slots: m,
		slotOf: l,
		logicalBytes: t.reduce((e, t) => e + t.bytes, 0),
		physicalBytes: m.reduce((e, t) => e + t.bytes, 0)
	};
}
function de(e, t) {
	for (let n of e) {
		let e = /* @__PURE__ */ new Map();
		for (let r of n.bind) {
			if (r.startsWith("w:")) continue;
			let i = t.slotOf[r];
			if (i === void 0) throw Error(`arena invalid: op ${n.name} binds unmapped buffer ${r}`);
			let a = e.get(i);
			if (a !== void 0 && a !== r) throw Error(`arena invalid: op ${n.name} aliases ${a} and ${r} to ${i}`);
			e.set(i, r);
		}
	}
}
//#endregion
//#region src/plan/executor.ts
var J = {
	rw: () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
	rwSrc: () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
	storage: () => GPUBufferUsage.STORAGE,
	logits: () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
}, Y = (e) => Object.keys(e).sort().map((t) => `${t}=${e[t]}`).join(","), X = class {
	device;
	plan;
	tensors;
	q8Kernel;
	length;
	markers;
	batch;
	arenaStats;
	gpuBytes = 0;
	buffers = /* @__PURE__ */ new Map();
	ownedBufs = [];
	staging;
	capBuf;
	segments = [];
	typeTable;
	typeRow;
	useSubgroups;
	q4Kernel;
	sgmKernel;
	sgmTile;
	policy;
	constructor(e, t, n, r, i) {
		this.device = e, this.plan = t, this.tensors = n, this.q8Kernel = r, this.length = t.length, this.markers = t.markers, this.batch = t.batch, this.useSubgroups = i?.subgroups === !0, this.q4Kernel = i?.q4Kernel, this.sgmKernel = i?.sgmKernel, this.sgmTile = i?.sgmTile ?? [32, 32], this.policy = i?.policy, this.arenaStats = this.buildBuffers(i?.arena !== !1), this.buildSegments(), t.rowSelect && (this.typeTable = this.resolve(t.rowSelect.table), this.typeRow = this.resolve(t.rowSelect.dst));
	}
	track(e, t) {
		return this.ownedBufs.push(e), this.gpuBytes += t, e;
	}
	resolve(e) {
		if (e.startsWith("w:")) {
			let t = this.tensors.get(e.slice(2));
			if (!t) throw Error(`weight tensor ${e.slice(2)} missing`);
			return t;
		}
		let t = this.buffers.get(e);
		if (!t) throw Error(`plan buffer ${e} missing`);
		return t;
	}
	buildBuffers(e) {
		let t = 0, n = 0, r = 0;
		if (e) {
			let e = this.plan.segments.flatMap((e) => e.ops), i = ue(e, this.plan.buffers, le(this.plan));
			de(e, i);
			for (let e of i.slots) {
				let t = this.track(this.device.createBuffer({
					size: e.bytes,
					usage: J[e.usage]()
				}), e.bytes);
				for (let n of e.members) this.buffers.set(n, t);
			}
			for (let e of this.plan.buffers) e.init && this.device.queue.writeBuffer(this.buffers.get(e.id), 0, e.init);
			t = i.logicalBytes, n = i.physicalBytes, r = i.slots.length;
		} else {
			for (let e of this.plan.buffers) {
				let r = this.track(this.device.createBuffer({
					size: e.bytes,
					usage: J[e.usage]()
				}), e.bytes);
				this.buffers.set(e.id, r), e.init && this.device.queue.writeBuffer(r, 0, e.init), t += e.bytes, n += e.bytes;
			}
			r = this.plan.buffers.length;
		}
		let i = this.plan.output.bytes;
		return this.staging = this.track(this.device.createBuffer({
			size: i,
			usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
		}), i), {
			logicalBytes: t,
			physicalBytes: n,
			logicalBuffers: this.plan.buffers.length,
			physicalBuffers: r
		};
	}
	buildSegments() {
		let e = /* @__PURE__ */ new Map(), t = (t) => {
			let n = !t.q8 && !t.q4 && t.kernel === "mmtile" && !!this.sgmKernel && (!this.policy || this.policy.useSgm), r = `${t.kernel}|${Y(t.constants)}${t.q8 ? "|q8" : t.q4 ? "|q4" : ""}${n ? "|sgm" : ""}`, i = e.get(r);
			if (!i) {
				let a = M[t.kernel], o;
				if (t.q4) {
					if (!this.q4Kernel) throw Error(`plan op ${t.kernel} is q4 but no q4Kernel was given`);
					o = this.q4Kernel(a, this.plan.f16);
				} else if (t.q8) {
					if (!this.q8Kernel) throw Error(`plan op ${t.kernel} is q8 but no q8Kernel was given`);
					o = this.q8Kernel(a, this.plan.f16);
				} else o = n ? this.sgmKernel(this.plan.f16) : j(a, this.plan.f16);
				this.useSubgroups && !n && (o = K(t.kernel, o)), i = this.device.createComputePipeline({
					layout: "auto",
					compute: {
						module: this.device.createShaderModule({ code: o }),
						entryPoint: "main",
						constants: t.constants
					}
				}), e.set(r, i);
			}
			return i;
		}, n = (e, t) => this.device.createBindGroup({
			layout: e.getBindGroupLayout(0),
			entries: t.bind.map((e, t) => ({
				binding: t,
				resource: { buffer: this.resolve(e) }
			}))
		}), r = (e) => {
			let r = t(e), i = !e.q8 && !e.q4 && e.kernel === "mmtile" && !!this.sgmKernel && (!this.policy || this.policy.useSgm), [a, o] = this.sgmTile, s = a === 16 ? "rows16" : "rows32", c = i ? [Math.ceil(e.constants.N / o), s] : e.dispatch;
			return {
				pipeline: r,
				bindGroup: n(r, e),
				dispatch: c,
				name: e.name,
				alts: (e.alts ?? []).map((r) => {
					let i = t({
						kernel: r.kernel,
						constants: e.constants,
						q8: e.q8,
						q4: e.q4
					}), a = this.policy && e.kernel === "mmtile" ? r.kernel === "mmtile8" ? this.policy.maxRowsTile8 : r.kernel === "mmtile16" ? this.policy.maxRowsTile16 : r.maxRows : r.maxRows;
					return {
						pipeline: i,
						bindGroup: n(i, e),
						dispatch: r.dispatch,
						maxRows: a
					};
				})
			};
		};
		for (let e of this.plan.segments) this.segments.push({
			name: e.name,
			prefix: e.prefix,
			ops: e.ops.map(r),
			captureOps: (e.captureOps ?? []).map(r),
			capture: (e.capture ?? []).map((e) => ({
				buffer: this.resolve(e.buffer),
				slot: e.slot
			})),
			skippable: !!e.skippable
		});
	}
	assertCapturable() {
		if (this.plan.f16) throw Error("capture needs an f32 plan: the capture copies and readCapture are f32");
		if (this.plan.batch !== 1) throw Error(`capture needs a plan of batch 1, this one has ${this.plan.batch}`);
		let e = this.plan.captureSlots * this.plan.captureSlotBytes, t = this.device.limits?.maxBufferSize ?? i.maxBufferSize;
		if (e > t) throw Error(`capture buffer needs ${e} B, maxBufferSize is ${t}`);
	}
	captureBuffer() {
		if (!this.capBuf) {
			let e = this.plan.captureSlots * this.plan.captureSlotBytes;
			this.capBuf = this.track(this.device.createBuffer({
				size: e,
				usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
			}), e);
		}
		return this.capBuf;
	}
	destroy() {
		for (let e of this.ownedBufs) e.destroy();
		this.ownedBufs.length = 0;
	}
	dim(e, t) {
		return e === "rows" ? t : e === "rows8" ? Math.ceil(t / 8) : e === "rows16" ? Math.ceil(t / 16) : e === "rows32" ? Math.ceil(t / 32) : e;
	}
	dispatchOp(e, t, n) {
		let r = t.alts.find((e) => n <= e.maxRows) ?? t;
		e.setPipeline(r.pipeline), e.setBindGroup(0, r.bindGroup), e.dispatchWorkgroups(this.dim(r.dispatch[0], n), this.dim(r.dispatch[1], n));
	}
	encode(e, t = {}) {
		let { ts: n, skip: r, dispatchNames: i } = t;
		e && this.assertCapturable();
		let a = this.device.createCommandEncoder(), o = 0, s = () => {
			let e = n ? {
				querySet: n.querySet,
				beginningOfPassWriteIndex: o * 2,
				endOfPassWriteIndex: o * 2 + 1
			} : void 0;
			return o += 1, a.beginComputePass(e ? { timestampWrites: e } : void 0);
		}, c = e ? this.length : t.seqLen ?? this.length, l = (e) => e.skippable && r ? e.ops.filter((e, t) => !r.has(t)) : e.ops, u = this.plan.rowSelect;
		if (u) {
			let e = Array.isArray(t.qtype) ? t.qtype : [t.qtype ?? 0];
			for (let t = 0; t < this.batch; t += 1) a.copyBufferToBuffer(this.typeTable, (e[t] ?? 0) * u.rowBytes, this.typeRow, t * u.rowBytes, u.rowBytes);
		}
		if (i) {
			if (!n) throw Error("dispatch profile needs timestamp resources");
			for (let e of this.segments) for (let t of e.ops) {
				i.push(`${e.prefix}${t.name}`);
				let n = s();
				this.dispatchOp(n, t, c), n.end();
			}
		} else if (!e && !n) {
			let e = s();
			for (let t of this.segments) for (let n of l(t)) this.dispatchOp(e, n, c);
			e.end();
		} else {
			let t = this.plan.captureSlotBytes;
			for (let n of this.segments) {
				let r = s();
				if (e) for (let e of n.captureOps) this.dispatchOp(r, e, c);
				for (let e of l(n)) this.dispatchOp(r, e, c);
				if (r.end(), e) for (let e of n.capture) a.copyBufferToBuffer(e.buffer, 0, this.captureBuffer(), e.slot * t, t);
			}
		}
		return a.copyBufferToBuffer(this.resolve(this.plan.output.buffer), 0, this.staging, 0, this.plan.output.bytes), n && (a.resolveQuerySet(n.querySet, 0, o * 2, n.resolve, 0), a.copyBufferToBuffer(n.resolve, 0, n.staging, 0, o * 16)), a.finish();
	}
	submit(e, t = {}) {
		this.device.queue.submit([this.encode(e, t)]);
	}
	run(e, t = !1) {
		this.submit(t, {
			seqLen: e,
			qtype: this.qtype
		});
	}
	get bytes() {
		return this.gpuBytes;
	}
	async kernelTimesMs(e, t = "pass", n = this.length) {
		let r = await this.profileForward(e, t, n);
		return r && r.times;
	}
	async profileForward(e, t = "pass", n = this.length) {
		if (!this.device.features.has("timestamp-query")) return null;
		let r = t === "dispatch", i = r ? this.segments.reduce((e, t) => e + t.ops.length, 0) : this.segments.length, a = this.timestampResources(i);
		this.upload(e);
		let o = r ? [] : this.segments.map((e) => e.name);
		if (this.device.queue.submit([this.encode(!1, {
			seqLen: r ? n : this.length,
			qtype: e.qtype,
			ts: a,
			dispatchNames: r ? o : void 0
		})]), o.length !== i) throw Error(`profile: ${o.length} timed passes, expected ${i}`);
		await a.staging.mapAsync(GPUMapMode.READ);
		let s = new BigUint64Array(a.staging.getMappedRange().slice(0));
		a.staging.unmap();
		let c = {};
		for (let e = 0; e < i; e += 1) c[o[e]] = Number(s[e * 2 + 1] - s[e * 2]) / 1e6;
		return {
			times: c,
			logits: await this.readLogits()
		};
	}
	tsResources;
	timestampResources(e) {
		if (this.tsResources && this.tsResources.count === e) return this.tsResources;
		this.tsResources && (this.tsResources.querySet.destroy(), this.tsResources.resolve.destroy(), this.tsResources.staging.destroy());
		let t = e * 16;
		return this.tsResources = {
			count: e,
			querySet: this.device.createQuerySet({
				type: "timestamp",
				count: e * 2
			}),
			resolve: this.device.createBuffer({
				size: t,
				usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC
			}),
			staging: this.device.createBuffer({
				size: t,
				usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
			})
		}, this.tsResources;
	}
	qtype;
	upload(e) {
		this.qtype = e.qtype;
		let t = this.plan.inputs, n = !this.plan.f16 && e.embeddings instanceof Uint16Array ? s(e.embeddings) : e.embeddings;
		if (this.device.queue.writeBuffer(this.resolve(t.embeddings), 0, n), this.device.queue.writeBuffer(this.resolve(t.mask), 0, e.mask), this.plan.buffers.some((e) => e.id === "kinfo")) {
			let t = this.plan.length, n = new Uint32Array(2 * this.plan.batch);
			for (let r = 0; r < this.plan.batch; r += 1) {
				let i = t, a = 0;
				for (let n = 0; n < t; n += 1) e.mask[r * t + n] > .5 && (i === t && (i = n), a = n);
				n[2 * r] = i, n[2 * r + 1] = a;
			}
			this.device.queue.writeBuffer(this.resolve("kinfo"), 0, n);
		}
		if (t.markers) {
			if (!e.packedMarkers) throw Error("plan needs packedMarkers");
			this.device.queue.writeBuffer(this.resolve(t.markers), 0, e.packedMarkers);
		}
		if (t.typeIds) {
			if (!e.typeIds) throw Error("plan needs typeIds");
			this.device.queue.writeBuffer(this.resolve(t.typeIds), 0, e.typeIds);
		}
		if (t.candidates) {
			if (!e.candidates) throw Error("plan needs candidates");
			let n = !this.plan.f16 && e.candidates instanceof Uint16Array ? s(e.candidates) : e.candidates;
			this.device.queue.writeBuffer(this.resolve(t.candidates), 0, n);
		}
	}
	async readOutputRaw() {
		let e = this.plan.output;
		await this.staging.mapAsync(GPUMapMode.READ);
		let t = this.staging.getMappedRange().slice(0, e.rows * e.cols * (this.plan.f16 ? 2 : 4));
		return this.staging.unmap(), t;
	}
	async readOutput() {
		let e = this.plan.output;
		await this.staging.mapAsync(GPUMapMode.READ);
		let t = this.staging.getMappedRange().slice(0);
		this.staging.unmap();
		let n = e.rows * e.cols;
		return e.dtype === "storage" && this.plan.f16 ? s(new Uint16Array(t, 0, n)) : new Float32Array(t, 0, n);
	}
	async readLogits() {
		await this.staging.mapAsync(GPUMapMode.READ);
		let e = new Float32Array(this.staging.getMappedRange().slice(0));
		return this.staging.unmap(), e;
	}
	async readCapture() {
		let e = this.captureBuffer();
		await e.mapAsync(GPUMapMode.READ);
		let t = new Float32Array(e.getMappedRange().slice(0));
		return e.unmap(), t;
	}
}, fe = /* @__PURE__ */ l({
	GpuBackend: () => Z,
	PlanExecutor: () => X,
	loadGpu: () => $,
	loadWeights: () => Q
}), Z = class {
	kh;
	weights;
	q8Kernel;
	q4Kernel;
	kind = "webgpu";
	weightBytes;
	constructor(e, t, n, r) {
		this.kh = e, this.weights = t, this.q8Kernel = n, this.q4Kernel = r, this.weightBytes = t.gpuBytes;
	}
	check(e) {
		F(e, this.kh.device.limits, (e) => this.weights.tensors.get(e)?.size);
	}
	runner(e) {
		return new X(this.kh.device, e, this.weights.tensors, this.q8Kernel, {
			subgroups: this.kh.hasSubgroups,
			q4Kernel: this.q4Kernel
		});
	}
	fitBatch(e, t) {
		return I(e, this.kh.device.limits, t);
	}
	prepare(e) {
		return a(this.kh, e);
	}
	call(e, t) {
		return n(this.kh, e, t);
	}
	info() {
		return {
			adapter: this.kh.adapterInfo,
			limitsMode: this.kh.limitsMode,
			subgroups: this.kh.hasSubgroups,
			timestamps: this.kh.hasTimestamps
		};
	}
	dispose() {
		this.kh.device.destroy();
	}
};
async function Q(t, n, r, a, c) {
	let { manifest: l, shardBytes: u, downloadBytes: d, fetchMs: f, bodyMs: p, sha256Ms: m } = await o(n, r), h = (e) => c && e.dtype === "f16" && !e.scalesOf, g = t.limits?.maxBufferSize ?? i.maxBufferSize;
	for (let e of l.tensors) {
		let t = Math.ceil((h(e) ? 2 * e.byteLength : e.byteLength) / 4) * 4;
		if (!e.keepOnCpu && t > g) throw Error(`tensor ${e.name} needs ${t} B, maxBufferSize is ${g}`);
	}
	let _ = /* @__PURE__ */ new Map(), v = 0, y = performance.now();
	for (let e of l.tensors) {
		if (e.keepOnCpu) continue;
		let n;
		if (h(e)) {
			let t = s(new Uint16Array(u[e.shard], e.offset, e.byteLength / 2));
			n = new Uint8Array(t.buffer);
		} else n = new Uint8Array(u[e.shard], e.offset, e.byteLength);
		let r = n.byteLength, i = Math.ceil(r / 4) * 4, a = t.createBuffer({
			size: i,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
		});
		if (r % 4 == 0) t.queue.writeBuffer(a, 0, n);
		else {
			let e = new Uint8Array(i);
			e.set(n), t.queue.writeBuffer(a, 0, e);
		}
		v += i, _.set(e.name, a);
	}
	let b = performance.now() - y, x = n.slice(0, n.lastIndexOf("/") + 1), S = await e(x, l, u, a);
	return {
		manifest: l,
		tensors: _,
		words: S.table,
		downloadBytes: d + S.bytes,
		gpuBytes: v,
		timing: {
			fetchMs: f,
			bodyMs: p,
			sha256Ms: m,
			uploadMs: b,
			...S.timing
		}
	};
}
async function $(e, t, n, r, i, a) {
	let o = n.quant?.scheme === "q4-g32", s = !o && !!n.quant && a !== !1, c = o ? (await import("./q4-Do4MZ32f.js")).q4Kernel : void 0, l = !o && n.quant && !s ? (await import("./q8-4eyUYo9R.js")).q8Kernel : void 0, u = await Q(e.device, t, n, r, i);
	if (s && await (await import("./q8decode-DZ1Y3eXi.js")).q8Decode(e.device, u, !i), n.quant?.positions === "load") {
		let t = new Set(n.tensors.filter((e) => e.dtype === "q8").map((e) => e.name)), { addPositionsGpu: r } = await import("./positions-gpu-QXTvKkh0.js");
		await r(e, u, n.spec, t, !i, l, X, F);
	}
	return {
		backend: new Z(e, u, l, c),
		...u
	};
}
//#endregion
export { Z as GpuBackend, X as PlanExecutor, $ as loadGpu, Q as loadWeights, j as n, fe as t };
