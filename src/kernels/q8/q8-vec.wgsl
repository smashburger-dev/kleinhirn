for (var wi = lane; wi < K8; wi += 32u) {
  let s = q8s(n * G + (wi >> 2u));
  let k0 = wi * 2u;
  let w0 = vec4<f32>(q8dec(w[n * K4 + k0], s));
  let w1 = vec4<f32>(q8dec(w[n * K4 + k0 + 1u], s));
  for (var r = 0u; r < M; r += 1u) {
    acc[r] += dot(vec4<f32>(a[r * K4 + k0]), w0) + dot(vec4<f32>(a[r * K4 + k0 + 1u]), w1);
  }
}
