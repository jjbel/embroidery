// All lengths inside a page are in "working pixels" (px): Ajji's page is about 1536 x 2600 px, a thread about 4 px wide.
export const BREEZE = /* glsl */`
uniform float uTime, uWave, uUnit;
uniform vec2 uSize;      // page size, px
uniform float uHang;     // 0: top edge is pegged at -y ; 1: rotated page, pegged along x
uniform vec2 uPhase;
float lift(vec2 p){                       // p in 0..1 of the page, returns height in px
  float down = uHang < .5 ? p.y : p.x;
  float side = uHang < .5 ? p.x : p.y;
  float t = uTime, a = uPhase.x;
  float free = .12 + .88 * down * down;   // pegs hold the top
  float w = sin(side * 5.1 + t * .9 + a + down * 1.7) * .55
          + sin(side * 9.7 - t * 1.3 + a * 2. + down * 3.1) * .22
          + sin(down * 6.3 - t * 1.6 + side * 2.2 + a) * .5
          + sin(down * 13. - t * 2.3 - side * 3.) * .09;
  return w * free * uWave * 62.;
}
vec3 place(vec2 q){                       // page px -> local position
  return vec3((q.x - uSize.x * .5) * uUnit, (uSize.y * .5 - q.y) * uUnit, lift(q / uSize) * uUnit);
}
vec3 slope(vec2 q){                       // surface normal in local space
  float e = 6.;
  float h = lift(q / uSize), hx = lift((q + vec2(e, 0.)) / uSize), hy = lift((q + vec2(0., e)) / uSize);
  return normalize(vec3(-(hx - h) / e, (hy - h) / e, 1.));
}`;

export const NOISE = /* glsl */`
float hash(vec2 p){ uvec2 q = uvec2(ivec2(floor(p + .5))); uint n = q.x * 1597334677u ^ q.y * 3812015801u; n = (n ^ (n >> 15)) * 2246822519u; n ^= n >> 13; return float(n & 0xffffffu) / 16777215.; }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1,0)), f.x), mix(hash(i + vec2(0,1)), hash(i + vec2(1,1)), f.x), f.y); }
vec3 srgb(vec3 c){ c = clamp(c, 0., 1.); return mix(12.92 * c, 1.055 * pow(max(c, vec3(1e-5)), vec3(.41667)) - .055, step(.0031308, c)); }
float fbm(vec2 p){ return noise(p) * .55 + noise(p * 2.03 + 7.) * .28 + noise(p * 4.1 + 3.) * .17; }`;

// ------------------------------------------------------------------------------------------------ thread
export const threadVert = /* glsl */`
precision highp float;
attribute vec4 aSeg;     // x0 y0 x1 y1, 0..65535 of the longer side
attribute vec4 aInfo;    // time, colour + kind*256, width + seed*256, motif
uniform vec3 uPal[32];
uniform float uProg, uSpan, uGap, uInkOn, uPx;
uniform int uHiCol, uHiKind;
uniform float uHi;
${BREEZE}
varying vec2 vP; varying vec4 vShape; varying vec3 vCol; varying vec2 vDir; varying vec3 vN; varying float vSeed, vGrow, vDim;
flat varying int vKind;
varying vec2 vPage;
void main(){
  float kind = floor(aInfo.y / 256.), ci = aInfo.y - kind * 256.;
  float seed = floor(aInfo.z / 256.), wd = (aInfo.z - seed * 256.) / 16.;
  vKind = int(kind + .5); vSeed = seed / 255.;
  vec2 a = aSeg.xy / 65535. * uSpan, b = aSeg.zw / 65535. * uSpan;
  vec2 d = b - a; float len = max(length(d), .001); vec2 u = d / len, n = vec2(-u.y, u.x);
  float t = aInfo.x / 65535.;
  float ov = .035; vGrow = clamp((uProg * (1. + ov) - t) / ov, 0., 1.);
  float hw = uGap * .5 * wd * 1.32, reach;
  vCol = vKind == 9 ? vec3(.13, .16, .42) : uPal[int(ci + .5)];
  vec2 c = position.xy; vec2 q;
  if (vKind == 8) { float r = len; hw = r; reach = r * 1.55; q = a + (u * c.x + n * c.y) * reach; vP = c * reach; }
  else {
    if (vKind == 9) hw = max(wd * .62, uPx * .55);
    if (vKind == 6) hw = uGap * .91;
    hw = max(hw, uPx * .5);
    float m = vKind == 9 ? uPx : hw * .9 + uPx;
    float s = mix(-m, len + m, c.x * .5 + .5);
    q = a + u * s + n * c.y * (hw + m); vP = vec2(s, c.y * (hw + m));
  }
  vShape = vec4(len, hw, 0., 0.);
  vDir = vec2(u.x, -u.y);
  vDim = 1.;
  if (vKind != 9 && ((uHiCol >= 0 && uHiCol != int(ci + .5)) || (uHiKind >= 0 && uHiKind != vKind))) vDim = 1. - uHi;
  vN = slope(q); vPage = q / uSize;
  vec3 pos = place(q);
  bool off = vGrow <= 0. || (vKind == 9 && uInkOn <= .01);
  gl_Position = off ? vec4(2., 2., 2., 1.) : projectionMatrix * modelViewMatrix * vec4(pos, 1.);
}`;

export const threadFrag = /* glsl */`
precision highp float;
uniform vec3 uLight; uniform float uInkOn, uRot, uShade, uFade;
uniform vec3 uCloth;
varying vec2 vP; varying vec4 vShape; varying vec3 vCol; varying vec2 vDir; varying vec3 vN; varying float vSeed, vGrow, vDim;
flat varying int vKind;
varying vec2 vPage;
${NOISE}
vec2 rot2(vec2 v){ return uRot > .5 ? vec2(v.y, -v.x) : v; }     // page space -> what the eye sees
float ell(vec2 p, vec2 r){ float k0 = length(p / r), k1 = length(p / (r * r)); return k0 * (k0 - 1.) / max(k1, 1e-4); }

// lit thread. v: -1..1 across, s: px along, tan: thread direction on the cloth (page px, y down)
vec3 yarn(vec3 base, float v, float s, vec2 dir, float rise, float hw, float px, float twist, out float hgt){
  hgt = sqrt(max(0., 1. - v * v));
  vec2 dd = rot2(dir), nn = vec2(dd.y, -dd.x);
  vec3 T = normalize(vec3(dd, rise));
  vec3 N = normalize(vec3(nn * v * .95 - dd * rise * .6, hgt + .25) + vec3(rot2(vN.xy), 0.) * 1.2);
  // plies: two or three strands wound round each other
  float per = hw * twist, ph = s / per + asin(clamp(v, -1., 1.)) / 3.1416 + vSeed * 7.;
  float lod = 1. - smoothstep(.12, .5, px / per);
  float f = abs(fract(ph) - .5) * 2.;
  float groove = mix(1., .62 + .38 * smoothstep(.0, .42, 1. - f), lod);
  N = normalize(N + vec3(nn * .35 - dd * .18, 0.) * (fract(ph) - .5) * 2. * lod);
  // single fibres, only once you are very close
  float fl = 1. - smoothstep(.02, .09, px / hw);
  float fib = fl > 0. ? mix(1., .86 + .28 * noise(vec2(s / hw * .9 + v * 2.2 + vSeed * 40., (v * 9. + s / per * 5.))), fl) : 1.;
  vec3 L = normalize(uLight), H = normalize(L + vec3(0., 0., 1.));
  float dif = max(dot(N, L), 0.);
  float th = dot(T, H), sp = pow(max(0., 1. - th * th), 26.) * (.35 + .65 * max(dot(N, H), 0.));
  float th2 = dot(normalize(T + N * .12), H), sp2 = pow(max(0., 1. - th2 * th2), 7.);
  vec3 col = base * (.40 + .74 * dif) * groove * fib;
  col += (base * .55 + .10) * sp2 * .24 * hgt + (base * .35 + .65) * sp * .26 * hgt * groove * fib;
  return col;
}
void main(){
  float px = max(length(vec2(dFdx(vP.x), dFdy(vP.x))), length(vec2(dFdx(vP.y), dFdy(vP.y))));
  float len = vShape.x, hw = vShape.y; vec2 Lp = rot2(uLight.xy); if (uRot > .5) Lp = vec2(-uLight.y, uLight.x);
  Lp.y = -Lp.y;                                                              // light direction in page px (y down)
  vec2 u = vec2(vDir.x, -vDir.y); vec2 sh = vec2(dot(Lp, u), dot(Lp, vec2(-u.y, u.x))) * hw * .55;   // shadow falls away from the light
  float cov, shd, h; vec3 col; float lm = dot(vCol, vec3(.3, .59, .11)); vec3 base = max(mix(vec3(lm), vCol, 1.22), 0.) * (1.20 + .12 * vSeed);
  if (vKind == 9) {
    float L2 = len * vGrow; float d = length(vP - vec2(clamp(vP.x, 0., L2), 0.)) - hw;
    cov = smoothstep(px * .6, -px * .6, d) * uInkOn * .82; gl_FragColor = vec4(srgb(vCol) * cov, cov) * uFade; return;
  }
  if (vKind == 8) {                                                          // French knot: thread wound twice round the needle
    float r = length(vP), R = hw, a = atan(vP.y, vP.x);
    float grow = mix(.35, 1., vGrow); R *= grow;
    float edge = R * (.965 + .035 * sin(a * 3. + vSeed * 9.));
    cov = smoothstep(px, -px, r - edge) * step(.001, vGrow);
    float q = r / R * 1.72 - a / 6.2832 + vSeed; float v = (fract(q) - .5) * 2.;
    vec2 rad = vP / max(r, .01); vec2 tan = vec2(rad.y, -rad.x);
    vec2 pr = u * rad.x + vec2(-u.y, u.x) * rad.y, pt = u * tan.x + vec2(-u.y, u.x) * tan.y;
    float bulk = clamp(1. - r / R, 0., 1.);
    col = yarn(base, v * .92, a * r + vSeed * 9., vec2(pt.x, -pt.y), 0., R * .3, px, 2.4, h);
    vec2 pv = rot2(vec2(pr.x, -pr.y)); float dome = dot(normalize(vec3(pv * r / R, .75)), normalize(uLight));
    col *= (.55 + .62 * max(dome, 0.)) * mix(.5, 1., smoothstep(.02, .3, r / R)) * mix(1., .72 + .28 * h, 1. - smoothstep(.2, .6, px / (R * .3)));
    shd = .5 * (1. - smoothstep(-R * .2, R * .5, length(vP + sh * .75) - R)) * vGrow;
  } else if (vKind == 6 || vKind == 7) {                                       // chain link: a loop held down by the next one
    float rt = hw * .43, b = hw - rt; float s = vP.x; float l2 = max(len * vGrow, .5);
    vec2 ab = vec2(l2 * .5 + rt * 1.15, b * mix(1., .82, smoothstep(.5, .0, s / l2)));
    vec2 p = vec2(s - l2 * .5 - rt * .4, vP.y); float e = ell(p, ab); float d = abs(e) - rt;
    cov = smoothstep(px * .7, -px * .7, d);
    vec2 g = normalize(p / (ab * ab) + 1e-5); vec2 tl = vec2(g.y, -g.x); vec2 pt = u * tl.x + vec2(-u.y, u.x) * tl.y;
    float ang = atan(p.y / ab.y, p.x / ab.x);
    col = yarn(base, clamp(e / rt, -1., 1.), ang * (ab.x + ab.y) * .5, vec2(pt.x, -pt.y), 0., rt, px, 3.2, h);
    col *= mix(.62, 1., smoothstep(-ab.x, -ab.x * .35, p.x));
    shd = .42 * (1. - smoothstep(-rt * .4, rt * 1.3, abs(ell(p + sh * .6, ab)) - rt));
    shd = max(shd, .3 * smoothstep(px, -px, e));                               // the inside of the loop is in shade
  } else {                                                                     // a straight stitch, in at one end, out at the other
    float L2 = max(len * vGrow, .01); float s = vP.x; float cap = min(hw * .8, L2 * .5);
    float d = length((vP - vec2(clamp(s, cap, L2 - cap), 0.)) * vec2(hw / max(cap, .1), 1.)) - hw;
    cov = smoothstep(px * .7, -px * .7, d);
    float k = clamp(s / max(L2, .1), 0., 1.);
    bool rope = vKind == 3 || vKind == 4 || vKind == 17;
    float rise = cos(k * 3.1416) * mix(.42, .16, smoothstep(12., 90., len));
    col = yarn(base, clamp(vP.y / hw, -1., 1.), s, vDir, rise, hw, px, rope ? 2.3 : 5.5, h);
    float e = min(s, L2 - s); float tiny = max(smoothstep(.25, 1.2, px / hw), rope ? .75 : 0.); col *= mix(mix(.52, .82, tiny), 1., smoothstep(-hw * .4, hw * 1.7, e));  // it dives into the cloth
    vec2 q = vP + sh; float ds = length(q - vec2(clamp(q.x, cap, max(L2 - cap, cap)), 0.)) - hw;
    shd = mix(.5, .26, tiny) * (1. - smoothstep(-hw * .35, hw * .8, ds));
  }
  float lum = dot(col, vec3(.3, .59, .11));
  col = mix(mix(vec3(lum), uCloth, .72), col, vDim); shd *= mix(.35, 1., vDim);
  col *= uShade;
  float a = cov + shd * (1. - cov);
  gl_FragColor = vec4(srgb(col) * cov, a) * uFade;
}`;

// ------------------------------------------------------------------------------------------------- cloth
export const clothVert = /* glsl */`
${BREEZE}
uniform float uRound;
varying vec2 vQ; varying vec3 vN; varying float vLift;
void main(){ vQ = ((vec2(uv.x, 1. - uv.y) - .5) * (uRound > .5 ? 1.12 : 1.) + .5) * uSize; vN = slope(vQ); vLift = lift(vQ / uSize); gl_Position = projectionMatrix * modelViewMatrix * vec4(place(vQ), 1.); }`;

export const clothFrag = /* glsl */`
precision highp float;
uniform vec3 uCloth, uLight; uniform vec2 uSize; uniform sampler2D uCov, uPhoto; uniform float uPhotoOn, uRot, uProg, uLinen, uShade, uTime, uFade, uRound;
varying vec2 vQ; varying vec3 vN; varying float vLift;
${NOISE}
vec2 rot2(vec2 v){ return uRot > .5 ? vec2(v.y, -v.x) : v; }
float cover(vec2 uv, float l){ vec2 o = step(vec2(0.), uv) * step(uv, vec2(1.)); return textureLod(uCov, uv, l).r * o.x * o.y; }
void main(){
  vec2 uv = vQ / uSize; float px = max(length(vec2(dFdx(vQ.x), dFdy(vQ.x))), length(vec2(dFdx(vQ.y), dFdy(vQ.y))));
  vec2 e = 9. / uSize;
  // the cloth puckers where stitches pull on it
  float c0 = cover(uv, 4.), cx = cover(uv + vec2(e.x, 0.), 4.) - cover(uv - vec2(e.x, 0.), 4.), cy = cover(uv + vec2(0., e.y), 4.) - cover(uv - vec2(0., e.y), 4.);
  float nearby = smoothstep(.0, .35, cover(uv, 6.) * 1.6);
  vec2 q = vQ / 1000.;
  float f0 = fbm(q * vec2(2.6, 6.5) + 3.), fx = fbm((q + vec2(.004, 0.)) * vec2(2.6, 6.5) + 3.), fy = fbm((q + vec2(0., .004)) * vec2(2.6, 6.5) + 3.);
  float g0 = noise(vQ / vec2(34., 21.)), gx = noise((vQ + vec2(2., 0.)) / vec2(34., 21.)), gy = noise((vQ + vec2(0., 2.)) / vec2(34., 21.));
  vec2 bump = vec2(fx - f0, fy - f0) * 5.5 * (1. - uLinen * .6) + vec2(gx - g0, gy - g0) * 1.5 * nearby * uProg + vec2(cx, cy) * .5 * uProg;
  vec3 N = normalize(vN + vec3(-bump.x, bump.y, 0.));
  // weave
  float w = mix(1.55, 3.3, uLinen); vec2 y = vQ / w; float lod = 1. - smoothstep(.22, .75, px / w);
  float weave = 1.; vec3 WN = vec3(0.);
  if (lod > 0.) {
    if (uLinen > .5) {
      vec2 id = floor(y), fr = fract(y) - .5; float over = mod(id.x + id.y, 2.);
      float th = .75 + .5 * hash(vec2(over > .5 ? id.x : id.y, over)); float a = over > .5 ? fr.x : fr.y, l = over > .5 ? fr.y : fr.x;
      float prof = sqrt(max(0., 1. - pow(a * 2.05 / th, 2.))) * (.72 + .28 * cos(l * 3.1416));
      weave = mix(.42, 1.12, prof) * (.93 + .14 * noise(vQ * vec2(over > .5 ? 6. : .8, over > .5 ? .8 : 6.))); WN = vec3(over > .5 ? vec2(a, 0.) : vec2(0., -a), 0.) * 1.4;
    } else {                                                                // satin: long warp floats, a tie every fifth yarn
      vec2 id = floor(y * vec2(1., .5)); float fx2 = fract(y.x) - .5; float tie = step(mod(id.y + id.x * 2., 5.), .5); float fy2 = fract(y.y * .5) - .5;
      weave = mix(.80 + .24 * sqrt(max(0., 1. - fx2 * fx2 * 3.6)), .72 + .1 * cos(fy2 * 6.28), tie); WN = vec3(fx2 * (1. - tie), -fy2 * tie, 0.) * .9;
    }
    N = normalize(N + WN * lod * .55);
  }
  weave = mix(mix(.95, .93, uLinen), weave, lod);
  float slub = uLinen > .5 ? .94 + .12 * noise(vQ * vec2(.02, .55)) * .6 + .05 * noise(vQ * vec2(.55, .02)) : 1.;
  vec3 Ne = normalize(vec3(rot2(N.xy), N.z)), L = normalize(uLight), H = normalize(L + vec3(0., 0., 1.));
  float dif = max(dot(Ne, L), 0.);
  vec3 T = normalize(vec3(rot2(vec2(0., 1.)), 0.) - Ne * dot(Ne, vec3(rot2(vec2(0., 1.)), 0.)));
  float th = dot(T, H); float sheen = pow(max(0., 1. - th * th), 18.) * pow(max(dot(Ne, H), 0.), 10.);
  float sheen2 = pow(max(dot(Ne, H), 0.), 60.);
  vec3 col = uCloth * mix(1.17, 1.24, uLinen) * (.34 + .80 * dif) * weave * slub + (uCloth * .7 + .3) * (sheen * .22 + sheen2 * .16) * (1. - uLinen * .85) * weave;
  // soft contact shade under the work, and a turned hem
  col *= 1. - .30 * uProg * smoothstep(.02, .55, cover(uv, 2.6)) - .10 * uProg * nearby;
  vec2 b = min(vQ, uSize - vQ); float ed = min(b.x, b.y); float hem = ed - 26.;
  if (uRound < .5) col *= 1. - .20 * exp(-hem * hem / 7.) + .10 * exp(-(hem + 4.) * (hem + 4.) / 7.);
  if (uPhotoOn > .001) { vec3 ph = texture2D(uPhoto, vec2(uv.x, 1. - uv.y)).rgb; ph = pow(ph, vec3(2.2)); col = mix(col, ph * (.62 + .5 * dif), uPhotoOn); }
  float a = smoothstep(0., px * 1.2, ed) * uFade;
  if (uRound > .5) { vec2 r = uSize * .5, c = (vQ - r) / (r * 1.10); float rr = length(c); a = smoothstep(1., 1. - px * 2. / r.y, rr) * uFade; col *= 1. - .5 * smoothstep(.9, 1., rr); }
  gl_FragColor = vec4(srgb(col * uShade) * a, a);
}`;

// ------------------------------------------------------------------------- shadow on the wall, line, pegs
export const wallVert = `varying vec2 vU; void main(){ vU = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }`;
export const shadowFrag = `precision highp float; varying vec2 vU; uniform vec2 uHalf; uniform float uSoft, uFade, uRound;
void main(){ vec2 p = abs((vU - .5) * 2. * (uHalf + uSoft)) - uHalf; float d = length(max(p, 0.)) + min(max(p.x, p.y), 0.); if (uRound > .5) d = (length((vU - .5) * 2. * (uHalf + uSoft) / (uHalf * 1.13)) - 1.) * uHalf.y; float a = 1. - smoothstep(-uSoft * .6, uSoft, d); gl_FragColor = vec4(0., 0., 0., a * a * .34 * uFade); }`;
export const lineFrag = `precision highp float; varying vec2 vU; uniform vec3 uCol; uniform float uLen, uFade;
void main(){ float v = (vU.y - .5) * 2.; float h = sqrt(max(0., 1. - v * v)); float t = fract(vU.x * uLen - v * .55); float g = .55 + .45 * smoothstep(0., .35, .5 - abs(t - .5)); float e = fwidth(v);
 float a = smoothstep(1., 1. - e, abs(v)); gl_FragColor = vec4(uCol * (.35 + .75 * h * (.6 - v * -.4)) * g * a, a) * uFade; }`;
export const pegFrag = `precision highp float; varying vec2 vU; uniform float uFade;
float box(vec2 p, vec2 b, float r){ vec2 d = abs(p) - b + r; return length(max(d, 0.)) + min(max(d.x, d.y), 0.) - r; }
void main(){ vec2 p = (vU - .5) * vec2(1., 3.); float e = fwidth(p.y); float w = .24 + .05 * p.y; float d = box(p, vec2(w, 1.32), .09);
 float grain = .92 + .08 * sin(p.x * 60. + sin(p.y * 4.) * 2.); vec3 c = vec3(.80, .60, .38) * grain * (.72 + .5 * sqrt(max(0., 1. - pow(p.x / .32, 2.))));
 c *= 1. - .55 * smoothstep(.035, .0, abs(p.x)) * step(p.y, .35); float sp = box(p - vec2(0., .28), vec2(.36, .07), .05); c = mix(c, vec3(.62, .64, .66) * (.6 + .6 * fract(p.x * 9.)), smoothstep(e, -e, sp));
 d = min(d, sp); float a = smoothstep(e, -e, d); gl_FragColor = vec4(c * a, a) * uFade; }`;

// the wooden hoop: two rings, the outer one split at the top and closed with a brass screw
export const hoopFrag = `precision highp float; varying vec2 vU; uniform vec2 uHalf; uniform vec3 uLight; uniform float uFade;
float h1(vec2 p){ uvec2 q = uvec2(ivec2(floor(p + .5))); uint n = q.x * 1597334677u ^ q.y * 3812015801u; n = (n ^ (n >> 15)) * 2246822519u; n ^= n >> 13; return float(n & 0xffffffu) / 16777215.; }
float n1(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(h1(i), h1(i + vec2(1, 0)), f.x), mix(h1(i + vec2(0, 1)), h1(i + vec2(1, 1)), f.x), f.y); }
void main(){ vec2 p = (vU - .5) * 2.; float r = length(p); vec2 q = p * uHalf; float a = atan(p.y, p.x); float th = min(1., uHalf.x / 6.); float w = .17 * th / uHalf.y;
 float x = (1. - r) / w - .12; float e = fwidth(x); float v = x < 1. ? x * 2. - 1. : (x - 1.) / .55 * 2. - 1.;
 float al = smoothstep(0., e, x) * smoothstep(1.55, 1.55 - e, x); float dome = sqrt(max(0., 1. - v * v));
 vec2 n = normalize(q / (uHalf * uHalf)); vec3 N = normalize(vec3(-n * v * -.9, dome + .3)); N.xy = -n * (v) * .8; N = normalize(vec3(N.xy, dome + .25)); float d = max(dot(N, normalize(uLight)), 0.);
 float g = n1(vec2(a * 46., v * 1.6)) * .5 + n1(vec2(a * 170., v * 4.)) * .3; vec3 c = mix(vec3(.80, .60, .36), vec3(.62, .41, .21), g) * (.42 + .72 * d); c += .10 * pow(d, 18.);
 c *= x < 1. ? 1. : .82; c *= 1. - .6 * exp(-pow((x - 1.) / .07, 2.));
 // the split at the top, held by two brass lugs and a screw
 float s = q.x / th, h = x * .17, e2 = fwidth(s); float slit = smoothstep(.02 + e2, .02, abs(s)) * step(x, 1.) * step(0., q.y); if (q.y < 0.) s = 9.; c = mix(c, vec3(.05), slit);
 vec2 g2 = vec2(abs(s) - .085, h - .085); float lug = max(abs(g2.x) - .034, abs(g2.y) - .062); vec3 brass = vec3(.86, .66, .30);
 c = mix(c, brass * (.55 + .6 * smoothstep(-.034, .02, -g2.x) + .35 * exp(-pow((h - .05) / .012, 2.))), smoothstep(e2, -e2, lug));
 float rod = max(abs(s) - .20, abs(h - .085) - .016); c = mix(c, brass * (.35 + .8 * smoothstep(.10, .072, h)) * (.8 + .2 * step(.5, fract(s * 60.))), smoothstep(e2, -e2, rod));
 float nut = max(abs(s - .20) - .035, abs(h - .085) - .045); c = mix(c, brass * (.45 + .75 * smoothstep(.13, .05, h)) * (.82 + .18 * step(.5, fract(h * 70.))), smoothstep(e2, -e2, nut));
 al = max(al, 0.);
 float under = smoothstep(2.3, 1.45, x) * step(1.5, x) * .45; 
 vec4 o = vec4(c * al, al); o.a = max(o.a, under * smoothstep(0., .3, x)); 
 gl_FragColor = o * uFade; }`;
