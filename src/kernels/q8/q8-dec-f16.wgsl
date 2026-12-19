// int8 to f16 without an int conversion (R5 H2): byte + 128 as the mantissa of f16 1024, minus 1152
// gives q exactly; then one f16 multiply. q * s is exact in f32 (8 + 11 significant bits), so the
// f16 product rounds the same value once, as f16(f32(q) * f32(s)) does: the same bits.
// unpack2x16float instead of bitcast<vec2<f16>>(u32): naga (Firefox 153) types that bitcast as
// vec2<f32> and rejects the module; 1024 + byte converts exactly both ways.
fn q8dec(x: u32, s: f32) -> vec4<f16> {
  let u = x ^ 0x80808080u;
  let lo = vec2<f16>(unpack2x16float((u & 0x00ff00ffu) | 0x64006400u)) - vec2<f16>(1152.0);
  let hi = vec2<f16>(unpack2x16float(((u >> 8u) & 0x00ff00ffu) | 0x64006400u)) - vec2<f16>(1152.0);
  return vec4<f16>(lo.x, hi.x, lo.y, hi.y) * f16(s);
}
