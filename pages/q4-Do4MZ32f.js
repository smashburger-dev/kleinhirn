import { n as e } from "./webgpu-backend-BPXYwtev.js";
//#region src/kernels/q4/q4-w.wgsl?raw
var t = "@group(0)@binding(1)var<storage,read>w:array<u32>;", n = "@group(0)@binding(4)var<storage,read>ws:array<u32>;fn q4sm(i:u32)->vec2<f32>{return unpack2x16float(ws[i]);}fn q4n(x:u32,j:u32)->f32{return f32((x>>(4u*j))&15u);}", r = "fn q4dec(x:u32,hi:u32,sm:vec2<f32>)->vec4<{{F}}>{let h=x>>(hi*16u);let u=vec4<f32>(f32(h&15u),f32((h>>4u)&15u),f32((h>>8u)&15u),f32((h>>12u)&15u));return vec4<{{F}}>(u*sm.x+sm.y);}", i = "q4dec(w[wr*(K4>>1u)+((t4+kv)>>1u)],(t4+kv)&1u,ss[ng*4u+q])", a = "f32({{F}}(q4n(w[col*(((K+31u)/32u)*4u)+(wi>>3u)],wi&7u)*q4sm(col*((K+31u)/32u)+(wi>>5u)).x+q4sm(col*((K+31u)/32u)+(wi>>5u)).y))", o = "for(var wi=lane;wi<K8;wi+=32u){let word=w[n*K8+wi];let sm=q4sm(n*G+(wi>>2u));let w0=vec4<f32>(q4dec(word,0u,sm));let w1=vec4<f32>(q4dec(word,1u,sm));let k0=wi*2u;for(var r=0u;r<M;r+=1u){acc[r]+=dot(vec4<f32>(a[r*K4+k0]),w0)+dot(vec4<f32>(a[r*K4+k0+1u]),w1);}}";
//#endregion
//#region src/kernels/q4.ts
function s(s, c) {
	if (!s.includes("{{WSDECL}}")) throw Error("q4Kernel: not a quantizable matmul kernel");
	if (s.includes("{{VECBODY}}")) return e(s.replace("{{WDECL}}", t.trimEnd()).replace("{{WSDECL}}", `${n}${r}`).replace("{{VECBODY}}", o.trimEnd()), c);
	if (s.includes("{{WDECLS}}")) return e(s.replace("{{WDECLS}}", t.trimEnd()).replace("{{WSDECL}}", n).replace("{{WLOADS}}", a), c);
	let l = s.match(/wid\.x\s*\*\s*(\d+)u/)?.[1];
	if (!l) throw Error("q4Kernel: tile width missing");
	let u = (e) => `ss[tid]=q4sm((col0+tid)*(K/32u)${e});`;
	return e(s.replace("{{WDECL}}", t.trimEnd()).replace("{{WSDECL}}", `${n}var<workgroup> ss: array<vec2<f32>, ${l}>;${r}`).replace("{{WLOAD}}", i.trimEnd()).replace(/workgroupBarrier\(\);/, `$&if(t4+8u<K4&&tid<${l}u){${u("+t4/8u+1u")}}`).replace(/for\s*\(\s*var t4/, `if(tid<${l}u){${u("")}}workgroupBarrier();$&`), c);
}
//#endregion
export { s as q4Kernel };
