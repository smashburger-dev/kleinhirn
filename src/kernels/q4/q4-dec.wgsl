fn q4dec(x: u32, hi: u32, sm: vec2<f32>) -> vec4<{{F}}> {
  let h = x >> (hi * 16u);
  let u = vec4<f32>(f32(h & 15u), f32((h >> 4u) & 15u), f32((h >> 8u) & 15u), f32((h >> 12u) & 15u));
  return vec4<{{F}}>(u * sm.x + sm.y);
}
