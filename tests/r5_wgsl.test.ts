// R5 stage 2: the q8 placeholders leave f16 and f32 WGSL byte for byte as before R5. The expected
// hashes are frozen from 80a21cd (`git show 80a21cd:src/kernels/<k>.wgsl`, plain ENABLE and F
// replacement), both raw and after tools/wgsl_compact.ts. Also: q8Kernel output and the
// shift-based int8 decode. Run with the Node hooks (npm test).

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { KERNELS, wgsl } from '../src/kernels/index.ts';
import { q8Kernel } from '../src/kernels/q8.ts';
import { q8DecodeKernel } from '../src/kernels/q8decode.ts';
import { compactWgsl } from '../tools/wgsl_compact.ts';

const sha = (s: string): string => createHash('sha256').update(s).digest('hex');

// sha256 of the pre-R5 output: [raw, compact] for f16 then f32, per kernel.
const FROZEN: Record<string, [string, string, string, string]> = {
  add: ['ad0f64fb74930cfd74eb610c10b07829e0651d2ba099c7002f7c8cb7b9f6d3fa', 'ea5a93197451c18c30d1dba5c8dd0ae2a9514f49d6f89429e3a6c565dde4dbaa', '2882dd7d0cca6b6b24bee3597d85948e682aa8c7142ab210a870764ea6814a43', '769914a4ecf67c3040f8a658f6d55e56cc48c3a3043fd1db8d81a86c7af43890'],
  attention: ['8f507d63ae3ae2f12260a7128fd2a3110153a7a8dfd7965db4a449a0106258f5', '257fdcf7e72b9b40b2430b8b475a697e56b001b6d79b36327fa2de5251593e98', 'a13a7c5722a0c21681014a391fb59b25e60bba43a2a477e38d52ed77faed181c', 'f0127ce8909d489ceaabdfd7e54a923d93538b9670e6d401475e5aea96ed2253'],
  attpv: ['a1376e1b4f1398431e1e51081ad940b1b00e851d77965a43035c079b0f7451df', '39e084e6003495c56acff26b5cc8cb3a531a9673bbaf3e0772a2d611ab032fb6', '8fd832da5f51eed23cc531241fd2662715c4aa43ac565485ae6f83286ee615eb', '11297296d8a13fd29c672177ca1daa891025250aec37272bb73e50167d583d21'],
  attrel: ['1beda18a29819985e7611fa1f7e7bf381ffc54ff208e14b451f52342fae162cf', 'bbea7fd3576f15f14f015a3a9fda7575a73fea019d0293a05fe63db82c7028ee', '5c3fdab63956cc4ec36a8a69dc04c0b899bdb867403da8541e9110307b2adecd', '280358dc80bf4dd7c4362cc8a34b4b11a1faee76b26535d5b749a485c28414b7'],
  attscore: ['a9dac2bd6284bea1b9813ea8bf532b34365c3118b6ebe7a3528ac36887cfd49a', '0fa1be6e8992e32da2375176ca1961315490da08e3b993f29d58c7b58cee28dd', '086ee3e87a8949a529c9e4a35a2428d756d32de981ca707ff57f34b39c1058d5', '84fb6f13edabf73010c0a2b8f0e42b2c3eab1beb548bc303a77cdf36f57eeb68'],
  attsoftmax: ['9c72ebba659834f3e125d49d13e582bb19a2926d1a580c2f24be8438434a1c33', '732bb40a827a1a3626f49ba55959023866a3de66910715f8c08c420559f75658', '9c72ebba659834f3e125d49d13e582bb19a2926d1a580c2f24be8438434a1c33', '732bb40a827a1a3626f49ba55959023866a3de66910715f8c08c420559f75658'],
  attsoftrel: ['40d2e821ca3625ab17308909889af32fa114b76478bb636ebc5372a576b72601', '1db6be1ee18a4812a782fc48c7a6c4d0319fa65e071745a5e40bac8612af7e70', '40d2e821ca3625ab17308909889af32fa114b76478bb636ebc5372a576b72601', '1db6be1ee18a4812a782fc48c7a6c4d0319fa65e071745a5e40bac8612af7e70'],
  embln: ['0734f0db153894e09b03a2e3961743c441b92db7213aea2a1304a65b8b3b897d', 'c3125978feb0a641fcde16aa187f93697e9e25cc76d9638b12f14772e601f296', '762dbf5738fb7470276ec145c1c0738392496955224d1d6c04b7510a0b35e05e', 'b563cd5205ecd50dddf3d199ad1a43da1dbb5a06b9ff26caed415e1c1c79fd56'],
  flash2: ['2411e6e1467f9bd02a85ebcfca739d3d9a4ef2ea9b8c5323007eb59dfc240fae', '47960c43f401a054872fd0cccd60ee12b317a6d1d42200b2388754524125afbf', 'a6344000c53a41525f3f7d87a7ff1a56a5861439b1b59b0524d6471e370d3304', '251d5eef884bd661e23edf5e2595ed3b120247137fbf46ae73d87749b1369d68'],
  gather: ['d1a75c1fb279be8adc97565fa5152f7c3d423226120b6b6671b1662b805034e2', 'e085730dbb849cabfda597925eac2a5b8b10e7abc7162bf0a458ae296f7baa34', 'b03d2b190b8845aa3c53b62f123064b8f71cc3740c2ac9b07dfd7c7684758c1a', 'c62627a14ab756a801445a385b8681c493c1eaa61a31267c74bbd70191c3394e'],
  geglu: ['1baf6cf0ee2d5761d7e580cc3b574842dd4eff0a12803d4e197d3fcfacb0df66', '4ba0db1399c12e04e5d4f9b9c890ce591e76991e7e42d2eba1ea1e45d9b7279a', 'c966f39ab99b2009d4ba16130ab22129fe52fb0e2689b3818186fd72a082077a', 'b339f9192587f2d5784f8cbde2939e4e381c49057da52fad7293ded025fde3a7'],
  im2col: ['697f49314642bd422a5206c96fdf337eadbfad5a6c9e07c4450361933462cee6', 'a2a32655d684e1c85d1b1ff084338c63bb2e3d9c111ad821deb7e66eae05c3f7', '3c862fbc8e5f13868299319a24c78acba4763b6850bfc7e67147d279a204b2d5', '34ba96bb3cf2678c3a9e9b76a91b3abd10a0be01a56d3177e2ec7c2431668de5'],
  layernorm: ['54b570dce239dc9a4ce93b9815460ae52cb431dec0330d071e2e2408b25fbaf9', 'da8b6b67347b7d1759afcd71d12c0ef76941ea70c08bce0d2cbbcb77d0a55fe6', '21bb7614e8628f62a4a9eba03d4c2f4dcae5e43deb01d2f462fa3c05a2de9b90', 'ca06178abe7613f9c72b6087bf6494baf7e9bffb1ca539aca937d2a6dacfd725'],
  masklogits: ['c1118eb384ef72894792c5001666b5b04580f812478ca028cf0ad01492ea1a76', '8a8097453f0d5f3818986047f3e7e4e649a6dce5f9cfb306cff16290cacf9af8', 'bf29ec9db4fa3a6421c20608c2960b7f8fe5efbe1da551b339c1bf749ce8167c', '9e52e5f3edc08588fb790dd666cf0b797b94cb42cf20747149a077b69e299e69'],
  matmul: ['1d29c4514e9118d1a3102d8c517e1713c50f6edb4f0bd862a4f862d242c93e53', '9d31374b25ea1b8578129083310ec87ff5e4cb83ae25300ce4c5489976f90603', 'f25fb8ce77e476eba8e7d0f756e843c49df635d9a5941563c5bd596c9f3134d4', 'f3c70a4e977750011a8fee34c230c725b4de007bb6990226e740d90551d5ff54'],
  mbattention: ['9c0b6832fa2ae65a7c4fb73cdf8ecfa6f581b07d39a4d624f334c1434e314211', '78ca1382d853299f30c94af7f4486ffcf84a877be5ea5b06e9aa91feeb3dd703', '6c9d0c357a069b6e0553decdcce0ae4a9d1a3d940b78e38976d53bc727306a99', '94aa5d7483a4b73e0bdda225400b4e8c868dfdaf34ee23ac8df57a3b959e440b'],
  mbflash: ['5835ef171f28d9998e6df500dce7d68c9085ca91178271cff590babab2d2fa85', '1754b1d8f1e28707036fdd9951afcd81f35330d5d58f4e7a292e96187f42d351', 'c20a69f4fe1a9767ae09810e54ae4d9d29d892f0fba9673904f7ffdf74fcd66f', 'c77eba01a839a387ba67f79c9d09a8ec6e7806c11eeb78c1c3342361df5846a5'],
  mmtile: ['fb77c065d28cd51bc73b72900e6b57491dd006b2043b04539ebe7fceeec64ba4', 'e71319dc0b2a31a46519da6a1116543178d99cad9d2cd11794fb97765db79379', '9471c9b779d5b007b50854e67937fcce2d1279eb7ae0fe6af247ebed5645c630', 'c49e57119a651fa19761ac4db633d1211d98be316201ddfe674c92d48502a491'],
  mmtile16: ['e0e74b29eafff5ac8b70960f3ca849a32f13699fedfac88c57771f70e6c3d068', 'd8985ef00b4cebb2181bf8393344b4c8618d43de7b9f6a43e8cd1b6e099a7f13', '0324b3da30542cf84395bb24d2b34367a833ffb46203b35b1e58077a03f30fa7', '629f9aafa118b2cf26ed798e91c2c64abc7c5dd942fe31cb79b974ce6dea7fbc'],
  mmtile8: ['a04cef6b860158f6637e49fe5cc940ed3dedd5aa40111ceb352e104b27b0b977', '538c44381829d1dae4e210250dc554e2b08aadec2d5a15cabd0b01dc2f0e6861', 'fb39341d86a86c53d0ec38d06a4c71dd28a9439a36118de39db002b91aad8070', '1be8d89cc28a0d487a0d26b57e9e91c86efdf89685b025a0c94376586966843e'],
  mmvec: ['3e93a4ea2065762c98f8f658102e603781780c9d80e496b203c0a98f74e74ac7', '7d4b15177ba2c330041669292f38d28103dd833025fcfe8032f875342c920027', '17a753f838f9fa874ec42c54b637c3c5b9045214268b4e5abc1d1eafc3ad8a44', '822ada6886fa7d30fc970d39f399cc67d5e6516a9727427902965773456fb6ae'],
  pool: ['81f59a64952b441fd8509e51dc38446b49f88a50944268b991ee216c18fb59b8', 'a08accc1b2ef1ef8599b506edb8652ef1859f0254e3e1d61fea1885013835850', '40b0392ee7bbc62a5497ef4e56511b7f1a83e9f5cf46795cd9b7f93c7eb0dd2a', '596df4a4c6dff2ac2dbc3f66c19fd0eaadf7f7d2c726b810c152df87c04ac481'],
  qknorm: ['03e9f47c5411d71ceb0adf41427fcec6716f8e3da0bb21ef2149b51a654d831e', '81e4a8259aff80dc33e5047334ae7bcb09bec00487c708830e1c10cf104d791c', '1f9cf1e37f4fe3e8f29a503c52d0dceced16fa907e47b46724818b4f448bd7a8', 'bfb902e66abe35a93d24ed0e657b154de2c35668eb755ea8a2a114bed84e7159'],
  rmsnorm: ['dc3d4049cda5e955aa8808a4e9c2226b401ccb19bbf3a095f7334a6d87572788', '02bab43eda5f863b56359e56d054ee22c339f8fadffebfd722d9b0c82e2d9a74', 'c6b6adae91a4c7ab9a7d3f855857b0d2e766db3655f591798a455aaa05b08972', '490a3000be1a5e9920af066a2b302d1f22cf4e22e99733e51cdcafc9333732c9'],
  rope: ['d8914971943e187b840b3c8278f0a47fc96129ff843e050cc87db05cf3361bd7', 'fc95dd12b4afadb4680905933ba21de9f2d319070942c6888e4c3ba07574a8e6', '32428619cbf2805928d07a2d2825b0aebc8cc0fec53e69edaefd19bea3e51659', '0dfb50a22034d92f67cbfe7e0ae78f6d03f35773adc908807ddce9845128e9ed'],
};

// The pre-R5 function: ENABLE and F only.
const pre = (src: string, f16: boolean): string =>
  src.replace('{{ENABLE}}', f16 ? 'enable f16;\n' : '').replaceAll('{{F}}', f16 ? 'f16' : 'f32');

test('frozen table covers all 25 kernels', () => {
  assert.equal(Object.keys(FROZEN).length, 25);
  assert.deepEqual(Object.keys(FROZEN).sort(), Object.keys(KERNELS).sort());
});

test('wgsl() output for f16 and f32 equals the pre-R5 output, raw', () => {
  for (const [name, src] of Object.entries(KERNELS)) {
    const [f16raw, , f32raw] = FROZEN[name];
    assert.equal(sha(wgsl(src, true)), f16raw, `${name} f16`);
    assert.equal(sha(wgsl(src, false)), f32raw, `${name} f32`);
  }
});

test('wgsl() output after tools/wgsl_compact.ts equals the pre-R5 output, compacted', () => {
  for (const [name, src] of Object.entries(KERNELS)) {
    const [, f16compact, , f32compact] = FROZEN[name];
    // Compaction keeps the token sequence; the plain texts of the placeholders are not compacted,
    // so the comparison re-compacts the result before hashing.
    assert.equal(sha(compactWgsl(wgsl(compactWgsl(src), true))), f16compact, `${name} f16`);
    assert.equal(sha(compactWgsl(wgsl(compactWgsl(src), false))), f32compact, `${name} f32`);
  }
});

test('q8Kernel: the four matmul kernels get binding 4 and no placeholder', () => {
  for (const name of ['mmtile', 'mmtile8', 'mmtile16', 'matmul']) {
    for (const f16 of [true, false]) {
      const out = q8Kernel(KERNELS[name as keyof typeof KERNELS], f16);
      assert.match(out, /@group\(0\) @binding\(4\) var<storage, read> ws: array<u32>;/, name);
      assert.match(out, /@group\(0\) @binding\(1\) var<storage, read> w: array<u32>;/, name);
      assert.equal(out.includes('{{'), false, `${name} placeholder left`);
      assert.equal(out.includes('enable f16;'), f16, `${name} enable`);
    }
  }
});

test('q8Kernel: other kernels and missing pieces throw', () => {
  assert.throws(() => q8Kernel(KERNELS.add, true), /not a q8 kernel/);
  assert.throws(() => q8Kernel(KERNELS.attention, false), /not a q8 kernel/);
});

test('q8Kernel: every q8 kernel loads through the int8 decoders', () => {
  for (const k of ['mmtile', 'mmtile8', 'mmtile16'] as const) {
    assert.match(q8Kernel(KERNELS[k], true), /q8dec\(w\[wr \* K4 \+ t4 \+ kv\]/, `${k} f16`);
    assert.match(q8Kernel(KERNELS[k], false), /q8dec\(w\[wr \* K4 \+ t4 \+ kv\]/, `${k} f32`);
    assert.ok(q8Kernel(KERNELS[k], true).includes('0x64006400u'), `${k} f16 bit trick`);
    assert.equal(q8Kernel(KERNELS[k], false).includes('0x64006400u'), false, `${k} f32 bit trick`);
  }
  assert.match(q8Kernel(KERNELS.matmul, false), /q8b\(w\[/);
});

// Seeded LCG, so the pseudo random cases are the same on every run.
const lcg = (seed: number) => (): number => {
  seed = (Math.imul(seed, 1103515245) + 12345) >>> 0;
  return seed / 2 ** 32;
};
const hasF16 = typeof Math.f16round === 'function';
const f16Skip = hasF16 ? false : 'Math.f16round needs Node >= 24';

test('q8 f16 decode: byte + 128 in the f16 mantissa minus 1152 is q, and one f16 multiply equals f16(f32(q) * f32(s))',
  { skip: f16Skip }, () => {
    for (let b = 0; b < 256; b += 1) {
      const q = b >= 128 ? b - 256 : b;
      const u = b ^ 0x80;
      assert.ok(Object.is(Math.f16round(Math.f16round(1024 + u) - 1152), q), `byte ${b}`);
    }
    const next = lcg(7);
    const scales = [1, 0.5, 0.000244140625, 6.103515625e-5, 1e-5, 3e-7, 5.960464477539063e-8, 0.0123, 0.000431, 2.5];
    for (let i = 0; i < 200; i += 1) scales.push(Math.f16round(1e-7 + next() * (0.1 - 1e-7)));
    const bad: string[] = [];
    for (const s0 of scales) {
      const s = Math.f16round(s0);
      for (let q = -127; q <= 127; q += 1) {
        const p = q * s;
        const once = Math.f16round(p);
        const twice = Math.f16round(Math.fround(p));
        if (!Object.is(once, twice) || !Object.is(Math.fround(p), p)) bad.push(`q=${q} s=${s}`);
      }
    }
    assert.deepEqual(bad, []);
  });

test('q8 f16 decode bit trick on a full u32 word: lanes come out in byte order', { skip: f16Skip }, () => {
  const next = lcg(11);
  for (let i = 0; i < 50; i += 1) {
    const x = Math.floor(next() * 2 ** 32) >>> 0;
    const u = (x ^ 0x80808080) >>> 0;
    const lo = ((u & 0x00ff00ff) | 0x64006400) >>> 0;
    const hi = (((u >>> 8) & 0x00ff00ff) | 0x64006400) >>> 0;
    // Little endian: h[0] is lo's low half (lo.x), h[1] its high half (lo.y), h[2] and h[3] those of hi.
    const h = new Float16Array(new Uint32Array([lo, hi]).buffer);
    const lanes = [h[0] - 1152, h[2] - 1152, h[1] - 1152, h[3] - 1152];
    const bytes = [0, 1, 2, 3].map((j) => {
      const b = (x >>> (8 * j)) & 255;
      return b >= 128 ? b - 256 : b;
    });
    assert.deepEqual(lanes, bytes, `word ${x.toString(16)}`);
  }
});

// The same shifts as the WGSL q8x4 and q8b helpers, on u32 values (JS shifts work on int32).
const q8x4 = (x: number): number[] => [
  (x << 24) >> 24, (x << 16) >> 24, (x << 8) >> 24, x >> 24,
];
const q8b = (x: number, j: number): number => (x << (24 - 8 * j)) >> 24;

test('int8 decode by shifts: every byte value in every byte position', () => {
  const bytes = [0x00, 0x7f, 0x80, 0x81, 0xff];
  const signed = (b: number) => (b >= 0x80 ? b - 256 : b);
  for (const b of bytes) {
    for (let j = 0; j < 4; j += 1) {
      const word = (b * 2 ** (8 * j)) >>> 0;
      assert.equal(q8b(word, j), signed(b), `q8b byte ${j} value ${b.toString(16)}`);
      assert.equal(q8x4(word)[j], signed(b), `q8x4 lane ${j} value ${b.toString(16)}`);
      for (let other = 0; other < 4; other += 1) {
        if (other !== j) assert.equal(q8x4(word)[other], 0, `lane ${other} of word with byte ${j}`);
      }
    }
  }
  // Four bytes at once: little endian, byte j is k offset j.
  const word = (0x81 | (0x7f << 8) | (0x80 << 16) | (0xff << 24)) >>> 0;
  assert.deepEqual(q8x4(word), [-127, 127, -128, -1]);
});

test('q8DecodeKernel: f16 storage enables f16 and writes vec4<f16>, f32 storage writes vec4<f32>', () => {
  const f16 = q8DecodeKernel(true);
  assert.ok(f16.includes('enable f16'));
  assert.ok(f16.includes('fn q8dec(x: u32, s: f32) -> vec4<f16>'));
  assert.ok(f16.includes('array<vec4<f16>>'));
  assert.ok(f16.includes('@binding(4)'));
  assert.ok(!f16.includes('{{'));
  const f32 = q8DecodeKernel(false);
  assert.ok(!f32.includes('enable f16'));
  assert.ok(f32.includes('array<vec4<f32>>'));
  assert.ok(f32.includes('@binding(4)'));
  assert.ok(!f32.includes('{{'));
});

test('no kernel bitcasts to an f16 type (naga in Firefox 153 types it as f32 and rejects the module)', async () => {
  const { readdirSync, readFileSync } = await import('node:fs');
  const dir = new URL('../src/kernels/', import.meta.url);
  const files = readdirSync(dir, { recursive: true }).map(String).filter((f) => f.endsWith('.wgsl'));
  assert.ok(files.length > 20);
  for (const f of files) {
    const code = readFileSync(new URL(f, dir), 'utf8').replace(/\/\/.*$/gm, '');
    assert.ok(!/bitcast<(vec[234]<)?f16>?>/.test(code), `${f} bitcasts to f16`);
  }
});
