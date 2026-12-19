import { i as e, n as t, r as n, t as r } from "./q8decode-DZ1Y3eXi.js";
import { n as i } from "./webgpu-backend-BPXYwtev.js";
//#region src/kernels/q8/q8-tile.wgsl?raw
var a = "q8dec(w[wr*K4+t4+kv],ss[ng*4u+q])", o = "f32({{F}}(q8b(w[(col*K+wi)>>2u],(col*K+wi)&3u)*q8s(col*((K+31u)/32u)+wi/32u)))", s = "for(var wi=lane;wi<K8;wi+=32u){let s=q8s(n*G+(wi>>2u));let k0=wi*2u;let w0=vec4<f32>(q8dec(w[n*K4+k0],s));let w1=vec4<f32>(q8dec(w[n*K4+k0+1u],s));for(var r=0u;r<M;r+=1u){acc[r]+=dot(vec4<f32>(a[r*K4+k0]),w0)+dot(vec4<f32>(a[r*K4+k0+1u]),w1);}}";
//#endregion
//#region src/kernels/q8.ts
function c(c, l) {
	if (!c.includes("{{WSDECL}}")) throw Error("q8Kernel: not a q8 kernel");
	if (c.includes("{{VECBODY}}")) return i(c.replace("{{WDECL}}", e.trimEnd()).replace("{{WSDECL}}", `${n}${l ? t : r}`).replace("{{VECBODY}}", s.trimEnd()), l);
	if (c.includes("{{WDECLS}}")) return i(c.replace("{{WDECLS}}", e.trimEnd()).replace("{{WSDECL}}", n).replace("{{WLOADS}}", o), l);
	let u = c.match(/wid\.x\s*\*\s*(\d+)u/)?.[1];
	if (!u) throw Error("q8Kernel: tile width missing");
	let d = (e) => `ss[tid]=q8s((col0+tid)*(K/32u)${e});`;
	return i(c.replace("{{WDECL}}", e.trimEnd()).replace("{{WSDECL}}", `${n}var<workgroup> ss: array<f32, ${u}>;${l ? t : r}`).replace("{{WLOAD}}", a.trimEnd()).replace(/workgroupBarrier\(\);/, `$&if(t4+8u<K4&&tid<${u}u){${d("+t4/8u+1u")}}`).replace(/for\s*\(\s*var t4/, `if(tid<${u}u){${d("")}}workgroupBarrier();$&`), l);
}
//#endregion
export { c as q8Kernel };
