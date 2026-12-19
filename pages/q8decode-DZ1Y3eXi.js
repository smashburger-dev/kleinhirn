import { n as e } from "./webgpu-backend-BPXYwtev.js";
//#region src/kernels/q8/q8-decode.wgsl?raw
var t = "{{ENABLE}}override K:u32=4u;@group(0)@binding(0)var<storage,read_write>o:array<vec4<{{F}}>>;{{DECLS}}@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_index)li:u32){let i=(wid.y*65535u+wid.x)*64u+li;if(i>=arrayLength(&o)){return;}let e=i*4u;o[i]=q8dec(w[i],q8s(e/K*((K+31u)/32u)+e%K/32u));}", n = "@group(0)@binding(1)var<storage,read>w:array<u32>;", r = "@group(0)@binding(4)var<storage,read>ws:array<u32>;fn q8x4(x:u32)->vec4<f32>{return vec4<f32>(vec4<i32>(bitcast<i32>(x<<24u),bitcast<i32>(x<<16u),bitcast<i32>(x<<8u),bitcast<i32>(x))>>vec4<u32>(24u));}fn q8b(x:u32,j:u32)->f32{return f32(bitcast<i32>(x<<(24u-8u*j))>>24u);}fn q8s(i:u32)->f32{return f32(unpack2x16float(ws[i>>1u])[i&1u]);}", i = "fn q8dec(x:u32,s:f32)->vec4<f16>{let u=x^0x80808080u;let lo=vec2<f16>(unpack2x16float((u&0x00ff00ffu)|0x64006400u))-vec2<f16>(1152.0);let hi=vec2<f16>(unpack2x16float(((u>>8u)&0x00ff00ffu)|0x64006400u))-vec2<f16>(1152.0);return vec4<f16>(lo.x,hi.x,lo.y,hi.y)*f16(s);}", a = "fn q8dec(x:u32,s:f32)->vec4<f32>{return q8x4(x)*s;}";
//#endregion
//#region src/kernels/q8decode.ts
function o(o) {
	if (!"{{ENABLE}}override K:u32=4u;@group(0)@binding(0)var<storage,read_write>o:array<vec4<{{F}}>>;{{DECLS}}@compute@workgroup_size(64)fn main(@builtin(workgroup_id)wid:vec3<u32>,@builtin(local_invocation_index)li:u32){let i=(wid.y*65535u+wid.x)*64u+li;if(i>=arrayLength(&o)){return;}let e=i*4u;o[i]=q8dec(w[i],q8s(e/K*((K+31u)/32u)+e%K/32u));}".includes("{{DECLS}}")) throw Error("q8DecodeKernel: placeholder missing");
	let s = n.trimEnd() + r + (o ? i : a);
	return e(t.replace("{{DECLS}}", s), o);
}
async function s(e, t, n) {
	let r = performance.now(), { manifest: i, tensors: a } = t, s = e.createShaderModule({ code: o(n) }), c = /* @__PURE__ */ new Map();
	for (let r of i.tensors) {
		if (r.dtype !== "q8") continue;
		let o = i.tensors.find((e) => e.scalesOf === r.name), [l, u] = r.shape;
		if (!o) throw Error(`q8Decode: ${r.name} has no scales`);
		if (u % 4 != 0) throw Error(`q8Decode: ${r.name} has K = ${u}, K must be a multiple of 4`);
		let d = a.get(r.name), f = a.get(o.name);
		if (!d || !f) throw Error(`q8Decode: ${r.name} is not on the GPU`);
		c.has(u) || c.set(u, e.createComputePipeline({
			layout: "auto",
			compute: {
				module: s,
				entryPoint: "main",
				constants: { K: u }
			}
		}));
		let p = c.get(u), m = l * u * (n ? 2 : 4), h = e.createBuffer({
			size: m,
			usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
		}), g = e.createBindGroup({
			layout: p.getBindGroupLayout(0),
			entries: [
				{
					binding: 0,
					resource: { buffer: h }
				},
				{
					binding: 1,
					resource: { buffer: d }
				},
				{
					binding: 4,
					resource: { buffer: f }
				}
			]
		}), _ = Math.ceil(l * u / 4 / 64), v = e.createCommandEncoder(), y = v.beginComputePass();
		y.setPipeline(p), y.setBindGroup(0, g), y.dispatchWorkgroups(Math.min(_, 65535), Math.ceil(_ / 65535)), y.end(), e.queue.submit([v.finish()]), d.destroy(), f.destroy(), a.set(r.name, h), a.delete(o.name), t.gpuBytes += m - d.size - f.size, r.dtype = n ? "f16" : "f32";
	}
	await e.queue.onSubmittedWorkDone(), t.timing.decodeMs = performance.now() - r;
}
//#endregion
export { n as i, i as n, s as q8Decode, r, a as t };
