// Two kinds of length are used here.
//   px     inside a motif, in the page's own "working pixels": a thread is about 4 px wide
//   world  on the cloth: the window is 10 units high
const NOISE = /* glsl */`
float hash(vec2 p){ uvec2 q = uvec2(ivec2(floor(p + .5))); uint n = q.x * 1597334677u ^ q.y * 3812015801u; n = (n ^ (n >> 15)) * 2246822519u; n ^= n >> 13; return float(n & 0xffffffu) / 16777215.; }
float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1,0)), f.x), mix(hash(i + vec2(0,1)), hash(i + vec2(1,1)), f.x), f.y); }
vec2 gdir(vec2 p){ float a = hash(p) * 6.2832; return vec2(cos(a), sin(a)); }
float gn(vec2 p){ vec2 i = floor(p), f = p - i, u = f * f * f * (f * (f * 6. - 15.) + 10.);                    // smooth gradient noise, about -.7 .. .7
  return mix(mix(dot(gdir(i), f), dot(gdir(i + vec2(1,0)), f - vec2(1,0)), u.x), mix(dot(gdir(i + vec2(0,1)), f - vec2(0,1)), dot(gdir(i + vec2(1,1)), f - vec2(1,1)), u.x), u.y); }
vec3 srgb(vec3 c){ c = clamp(c, 0., 1.); return mix(12.92 * c, 1.055 * pow(max(c, vec3(1e-5)), vec3(.41667)) - .055, step(.0031308, c)); }`;

// the breeze: slow waves running down the cloth, held still along the top by the pegs
const BREEZE = /* glsl */`
uniform float uTime, uWave, uPhase; uniform vec2 uSheet;
float lift(vec2 P){
  float t = uTime, a = uPhase, d = clamp(.5 - P.y / uSheet.y, 0., 1.), free = .18 + .82 * d;
  return free * uWave * .085 * (sin(P.x * .82 + t * .9 + a + P.y * .5) * .6 + sin(P.x * 1.7 - t * 1.25 + a * 2. - P.y * .9) * .28 + sin(P.y * 1.45 + t * 1.5 + P.x * .35 + a) * .5 + sin(P.y * 3.1 + t * 2.1 - P.x * .8) * .1);
}
vec2 sway(vec2 P){ float e = .04, h = lift(P); return vec2(lift(P + vec2(e, 0.)) - h, lift(P + vec2(0., e)) - h) / e; }`;

// daylight from the window, or one small lamp that follows the pointer
const LIGHT = /* glsl */`
uniform vec3 uLight, uLamp; uniform float uNight, uReach;
varying vec3 vW;
vec3 toLight(){ return normalize(mix(uLight, uLamp - vW, uNight)); }
vec3 glow(){ float d = length(uLamp - vW) / uReach; vec3 lamp = vec3(1.75, 1.10, .52) / (1. + d * d * d * d) + vec3(.022, .026, .05); return mix(vec3(1.), lamp, uNight); }`;

const MOTIF = /* glsl */`
uniform highp sampler2D uMot;      // per motif: its centre on the page, its place on the cloth, turn and size
vec4 M0, M1;
void motif(float g){ int i = int(g + .5); M0 = texelFetch(uMot, ivec2(i, 0), 0); M1 = texelFetch(uMot, ivec2(i, 1), 0); }
vec2 turn(vec2 v){ return vec2(v.x * M1.x - v.y * M1.y, -(v.x * M1.y + v.y * M1.x)); }        // page (y down) -> eye (y up)
vec2 onCloth(vec2 q){ return M0.zw + turn(q - M0.xy) * M1.z; }`;

// ------------------------------------------------------------------------------------------------ thread
export const threadVert = /* glsl */`
precision highp float; precision highp int;
attribute vec4 aSeg;     // x0 y0 x1 y1, 0..65535 of the longer side of the page
attribute vec4 aInfo;    // time, colour + kind*256, width + seed*256, motif
uniform highp sampler2D uPal, uFold;
uniform float uProg, uSpan, uGap, uInkOn, uPx;
uniform int uHiCol, uHiKind;
uniform float uHi;
${BREEZE}
${MOTIF}
varying vec2 vP, vU, vV; varying vec4 vShape; varying vec3 vCol, vW; varying vec2 vS; varying float vSeed, vGrow, vDim;
flat varying int vKind;
void main(){
  motif(aInfo.w);
  float kind = floor(aInfo.y / 256.), ci = aInfo.y - kind * 256.;
  float seed = floor(aInfo.z / 256.), wd = (aInfo.z - seed * 256.) / 16., px = uPx / M1.z;
  vKind = int(kind + .5); vSeed = seed / 255.;
  vec2 a = aSeg.xy / 65535. * uSpan, b = aSeg.zw / 65535. * uSpan;
  vec2 d = b - a; float len = max(length(d), .001); vec2 u = d / len, n = vec2(-u.y, u.x);
  float t = aInfo.x / 65535.;
  float ov = .035; vGrow = clamp((uProg * (1. + ov) - t) / ov, 0., 1.);
  float hw = uGap * .5 * wd * 1.32, reach;
  vCol = vKind == 9 ? vec3(.13, .16, .42) : texelFetch(uPal, ivec2(int(ci + .5), 0), 0).rgb;
  vec2 c = position.xy; vec2 q;
  if (vKind == 8) { float r = len; hw = r; reach = r * 1.55; q = a + (u * c.x + n * c.y) * reach; vP = c * reach; }
  else {
    if (vKind == 9) hw = max(wd * .62, px * .55);
    if (vKind == 6) hw = uGap * .91;
    hw = max(hw, px * .5);
    float m = vKind == 9 ? px : hw * .9 + px;
    float s = mix(-m, len + m, c.x * .5 + .5);
    q = a + u * s + n * c.y * (hw + m); vP = vec2(s, c.y * (hw + m));
  }
  vShape = vec4(len, hw, 0., 0.);
  vU = turn(u); vV = turn(n);
  vDim = 1.;
  if (vKind != 9 && ((uHiCol >= 0 && uHiCol != int(ci + .5)) || (uHiKind >= 0 && uHiKind != vKind))) vDim = 1. - uHi;
  vec2 P = onCloth(q); vS = sway(P) + textureLod(uFold, P / uSheet + .5, 0.).rg * .7;
  vec4 w = modelMatrix * vec4(P, lift(P), 1.); vW = w.xyz;
  bool off = vGrow <= 0. || (vKind == 9 && uInkOn <= .01) || M1.w < .01;
  gl_Position = off ? vec4(2., 2., 2., 1.) : projectionMatrix * viewMatrix * w;
}`;

export const threadFrag = /* glsl */`
precision highp float; precision highp int;
uniform float uInkOn, uFade;
uniform vec3 uCloth;
varying vec2 vP, vU, vV; varying vec4 vShape; varying vec3 vCol; varying vec2 vS; varying float vSeed, vGrow, vDim;
flat varying int vKind;
${NOISE}
${LIGHT}
float ell(vec2 p, vec2 r){ float k0 = length(p / r), k1 = length(p / (r * r)); return k0 * (k0 - 1.) / max(k1, 1e-4); }

// lit thread. v: -1..1 across, s: px along, dd: which way the thread runs, as the eye sees it
vec3 yarn(vec3 base, float v, float s, vec2 dd, float rise, float hw, float px, float twist, vec3 L, out float hgt){
  hgt = sqrt(max(0., 1. - v * v));
  vec2 nn = vec2(dd.y, -dd.x);
  vec3 T = normalize(vec3(dd, rise));
  vec3 N = normalize(vec3(nn * v * .95 - dd * rise * .6, hgt + .25) - vec3(vS, 0.) * 1.1);
  // plies: two or three strands wound round each other
  float per = hw * twist, ph = s / per + asin(clamp(v, -1., 1.)) / 3.1416 + vSeed * 7.;
  float lod = 1. - smoothstep(.12, .5, px / per);
  float f = abs(fract(ph) - .5) * 2.;
  float groove = mix(1., .62 + .38 * smoothstep(.0, .42, 1. - f), lod);
  N = normalize(N + vec3(nn * .35 - dd * .18, 0.) * (fract(ph) - .5) * 2. * lod);
  // single fibres, only once you are very close
  float fl = 1. - smoothstep(.02, .09, px / hw);
  float fib = fl > 0. ? mix(1., .86 + .28 * noise(vec2(s / hw * .9 + v * 2.2 + vSeed * 40., (v * 9. + s / per * 5.))), fl) : 1.;
  vec3 H = normalize(L + vec3(0., 0., 1.));
  float dif = max(dot(N, L), 0.);
  float th = dot(T, H), sp = pow(max(0., 1. - th * th), 26.) * (.35 + .65 * max(dot(N, H), 0.));
  float th2 = dot(normalize(T + N * .12), H), sp2 = pow(max(0., 1. - th2 * th2), 7.), k = 1. + uNight * 1.5;
  vec3 col = base * (.40 + .74 * dif) * groove * fib;
  col += (base * .55 + .10) * sp2 * .24 * hgt * k + (base * .35 + .65) * sp * .28 * hgt * groove * fib * k;
  return col;
}
void main(){
  float px = max(length(vec2(dFdx(vP.x), dFdy(vP.x))), length(vec2(dFdx(vP.y), dFdy(vP.y))));
  float len = vShape.x, hw = vShape.y; vec3 L = toLight();
  vec2 U = normalize(vU), V = normalize(vV), sh = vec2(dot(L.xy, U), dot(L.xy, V)) * hw * .55;   // the shadow falls away from the light
  float cov, shd, h; vec3 col; float lm = dot(vCol, vec3(.3, .59, .11)); vec3 base = max(mix(vec3(lm), vCol, 1.22), 0.) * (1.20 + .12 * vSeed);
  if (vKind == 9) {
    float L2 = len * vGrow; float d = length(vP - vec2(clamp(vP.x, 0., L2), 0.)) - hw;
    cov = smoothstep(px * .6, -px * .6, d) * uInkOn * .82; gl_FragColor = vec4(srgb(vCol * glow()) * cov, cov) * uFade; return;
  }
  if (vKind == 8) {                                                          // French knot: thread wound twice round the needle
    float r = length(vP), R = hw, a = atan(vP.y, vP.x);
    float grow = mix(.35, 1., vGrow); R *= grow;
    float edge = R * (.965 + .035 * sin(a * 3. + vSeed * 9.));
    cov = smoothstep(px, -px, r - edge) * step(.001, vGrow);
    float q = r / R * 1.72 - a / 6.2832 + vSeed; float v = (fract(q) - .5) * 2.;
    vec2 rad = vP / max(r, .01); vec2 tan = vec2(rad.y, -rad.x);
    float bulk = clamp(1. - r / R, 0., 1.);
    col = yarn(base, v * .92, a * r + vSeed * 9., U * tan.x + V * tan.y, 0., R * .3, px, 2.4, L, h);
    vec2 pv = U * rad.x + V * rad.y; float dome = dot(normalize(vec3(pv * r / R, .75)), L);
    col *= (.55 + .62 * max(dome, 0.)) * mix(.5, 1., smoothstep(.02, .3, r / R)) * mix(1., .72 + .28 * h, 1. - smoothstep(.2, .6, px / (R * .3)));
    shd = .5 * (1. - smoothstep(-R * .2, R * .5, length(vP + sh * .75) - R)) * vGrow;
  } else if (vKind == 6 || vKind == 7) {                                       // chain link: a loop held down by the next one
    float rt = hw * .43, b = hw - rt; float s = vP.x; float l2 = max(len * vGrow, .5);
    vec2 ab = vec2(l2 * .5 + rt * 1.15, b * mix(1., .82, smoothstep(.5, .0, s / l2)));
    vec2 p = vec2(s - l2 * .5 - rt * .4, vP.y); float e = ell(p, ab); float d = abs(e) - rt;
    cov = smoothstep(px * .7, -px * .7, d);
    vec2 g = normalize(p / (ab * ab) + 1e-5); vec2 tl = vec2(g.y, -g.x);
    float ang = atan(p.y / ab.y, p.x / ab.x);
    col = yarn(base, clamp(e / rt, -1., 1.), ang * (ab.x + ab.y) * .5, U * tl.x + V * tl.y, 0., rt, px, 3.2, L, h);
    col *= mix(.62, 1., smoothstep(-ab.x, -ab.x * .35, p.x));
    shd = .42 * (1. - smoothstep(-rt * .4, rt * 1.3, abs(ell(p + sh * .6, ab)) - rt));
    shd = max(shd, .3 * smoothstep(px, -px, e));                               // the inside of the loop is in shade
  } else {                                                                     // a straight stitch, in at one end, out at the other
    float L2 = max(len * vGrow, .01); float s = vP.x; float cap = min(hw * .8, L2 * .5);
    float d = length((vP - vec2(clamp(s, cap, L2 - cap), 0.)) * vec2(hw / max(cap, .1), 1.)) - hw;
    cov = smoothstep(px * .7, -px * .7, d);
    float k = clamp(s / max(L2, .1), 0., 1.);
    bool rope = vKind == 3 || vKind == 4 || vKind == 17 || vKind == 12 || vKind >= 18;
    float rise = cos(k * 3.1416) * mix(.42, .16, smoothstep(12., 90., len));
    col = yarn(base, clamp(vP.y / hw, -1., 1.), s, U, rise, hw, px, rope ? 2.3 : 5.5, L, h);
    float e = min(s, L2 - s); float tiny = max(smoothstep(.25, 1.2, px / hw), rope ? .75 : 0.); col *= mix(mix(.52, .82, tiny), 1., smoothstep(-hw * .4, hw * 1.7, e));  // it dives into the cloth
    vec2 q = vP + sh; float ds = length(q - vec2(clamp(q.x, cap, max(L2 - cap, cap)), 0.)) - hw;
    shd = mix(.5, .26, tiny) * (1. - smoothstep(-hw * .35, hw * .8, ds));
  }
  float lum = dot(col, vec3(.3, .59, .11));
  col = mix(mix(vec3(lum), uCloth, .72), col, vDim) * glow(); shd *= mix(.35, 1., vDim);
  float a = cov + shd * (1. - cov);
  gl_FragColor = vec4(srgb(col) * cov, a) * uFade;
}`;

// ------------------------------------------------------------------- once per cloth: where the stitches are, and how it folds
export const coverVert = /* glsl */`
precision highp float; precision highp int;
attribute vec4 aSeg, aInfo; uniform float uSpan, uGap, uGrain; uniform vec2 uSheet;
${MOTIF}
void main(){ motif(aInfo.w); vec2 a = aSeg.xy / 65535. * uSpan, b = aSeg.zw / 65535. * uSpan, d = b - a; float l = max(length(d), .001); vec2 u = d / l, n = vec2(-u.y, u.x), c = position.xy;
  bool knot = floor(aInfo.y / 256.) == 8.; float w = max(uGap * .8, uGrain / M1.z);
  vec2 q = knot ? a + c * l : a + u * mix(-w * .3, l + w * .3, c.x * .5 + .5) + n * c.y * w; vec2 P = onCloth(q);
  gl_Position = M1.w < .01 ? vec4(2.) : vec4(P / uSheet * 2., 0., 1.); }`;
export const coverFrag = `precision highp float; void main(){ gl_FragColor = vec4(1.); }`;
export const flatVert = `varying vec2 vU; void main(){ vU = uv; gl_Position = vec4(position.xy * 2., 0., 1.); }`;
// rg: slope of the broad folds.  ba: slope of the little wrinkles that run out from the sewing
export const foldFrag = /* glsl */`
precision highp float; varying vec2 vU; uniform vec2 uSheet; uniform float uSeed, uDrape, uTilt, uPuck; uniform sampler2D uCov;
${NOISE}
float fold(vec2 p){ float c = cos(uTilt), s = sin(uTilt); p = vec2(p.x * c + p.y * s, p.y * c - p.x * s) + uSeed * 7.3;
  p += 1.3 * vec2(gn(p * .19), gn(p * .19 + 31.7));
  float a = gn(vec2(p.x * .10, p.y * .30)), b = gn(vec2(p.x * .22, p.y * .62) + 9.1), d = gn(vec2(p.x * .45, p.y * 1.25) + 50.3);
  return a * 1.75 + b * .62 + d * .13 * smoothstep(-.25, .35, a); }
float cover(vec2 uv, float l){ vec2 o = smoothstep(vec2(-.02), vec2(.02), uv) * smoothstep(vec2(1.02), vec2(.98), uv); return textureLod(uCov, clamp(uv, 0., 1.), l).r * o.x * o.y; }
float soft(vec2 uv, float r){ float s = 0.; for (int i = 0; i < 12; i++) { float a = float(i) * 2.4, k = sqrt((float(i) + .5) / 12.); s += cover(uv + vec2(cos(a), sin(a)) * k * r / uSheet, 4.); } return s / 12.; }
float streak(vec2 P, vec2 g){ float s = 0.; for (int i = -5; i <= 5; i++) s += gn((P + g * float(i) * .11) * 2.6 + uSeed * 3.1); return s / 3.4; }
void main(){
  vec2 P = (vU - .5) * uSheet; float e = .03;
  float h = fold(P); vec2 f = vec2(fold(P + vec2(e, 0.)) - h, fold(P + vec2(0., e)) - h) / e * uDrape;
  float r = .45, c = soft(vU, .55); vec2 g = vec2(soft(vU + vec2(r, 0.) / uSheet, .6) - soft(vU - vec2(r, 0.) / uSheet, .6), soft(vU + vec2(0., r) / uSheet, .6) - soft(vU - vec2(0., r) / uSheet, .6));
  float gl = length(g); vec2 k = vec2(0.);
  if (gl > .004) { vec2 u = g / gl, t = vec2(-u.y, u.x); float w = smoothstep(.0, .12, c) * (1. - .75 * smoothstep(.35, .8, c)) * smoothstep(.004, .05, gl);
    k = (t * (streak(P + t * .05, u) - streak(P - t * .05, u)) / .1 * .085 + g * .16) * w * uPuck; }
  gl_FragColor = vec4(f, k);
}`;

// ------------------------------------------------------------------------------------------------- cloth
export const clothVert = /* glsl */`
precision highp float;
${BREEZE}
varying vec2 vQ, vS; varying vec3 vW;
void main(){ vQ = (uv - .5) * uSheet; vS = sway(vQ); vec4 w = modelMatrix * vec4(vQ, lift(vQ), 1.); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`;

export const clothFrag = /* glsl */`
precision highp float; precision highp int;
uniform vec3 uCloth; uniform vec2 uSheet; uniform sampler2D uCov; uniform highp sampler2D uFold; uniform float uProg, uLinen, uFade, uRound, uK;
varying vec2 vQ, vS;
${NOISE}
${LIGHT}
float cover(vec2 uv, float l){ vec2 o = step(vec2(0.), uv) * step(uv, vec2(1.)); return textureLod(uCov, uv, l).r * o.x * o.y; }
void main(){
  vec2 uv = vQ / uSheet + .5, q = vec2(vQ.x, -vQ.y) / uK; float px = max(length(vec2(dFdx(q.x), dFdy(q.x))), length(vec2(dFdx(q.y), dFdy(q.y))));
  vec4 F = texture2D(uFold, uv); vec2 s = F.rg + F.ba * uProg + vS;
  // the weave, once you are near enough to see it
  float w = mix(1.45, 3.3, uLinen); vec2 y = q / w; float lod = 1. - smoothstep(.25, .8, px / w), weave = 1.; vec2 ws = vec2(0.);
  if (lod > 0.) {
    if (uLinen > .5) {
      vec2 id = floor(y), fr = fract(y) - .5; float over = mod(id.x + id.y, 2.);
      float th = .75 + .5 * hash(vec2(over > .5 ? id.x : id.y, over)); float a = over > .5 ? fr.x : fr.y, l = over > .5 ? fr.y : fr.x;
      float prof = sqrt(max(0., 1. - pow(a * 2.05 / th, 2.))) * (.72 + .28 * cos(l * 3.1416));
      weave = mix(.42, 1.12, prof) * (.93 + .14 * noise(q * vec2(over > .5 ? 6. : .8, over > .5 ? .8 : 6.))); ws = (over > .5 ? vec2(-a, 0.) : vec2(0., a)) * 1.4;
    } else {                                                                // satin: each silk yarn floats over seven and dives under one
      float id = floor(y.x), fx = fract(y.x) - .5, r = y.y * .16 + mod(id * 3., 8.) / 8. + hash(vec2(id, 3.)) * .05, fy = fract(r), dive = smoothstep(.09, .0, min(fy, 1. - fy));
      float silk = .94 + .12 * noise(vec2(q.x * 3.1, q.y * .16)); weave = mix(.84 + .20 * sqrt(max(0., 1. - fx * fx * 3.8)), .84, dive * .7) * silk; ws = vec2(-fx * .55, (fy - .5) * .14);
    }
    s += ws * lod * .5;
  }
  weave = mix(mix(.96, .93, uLinen), weave, lod);
  vec3 N = normalize(vec3(-s, 1.)), L = toLight(), H = normalize(L + vec3(0., 0., 1.)); float dif = max(dot(N, L), 0.);
  vec3 col;
  if (uLinen > .5) {
    float slub = .95 + .07 * noise(q * vec2(.02, .55)) + .05 * noise(q * vec2(.55, .02));
    col = uCloth * 1.24 * (.34 + .80 * dif) * weave * slub;
  } else {
    // silk satin: light slides along the long warp floats, so it gathers in soft bands across the folds
    vec3 T = normalize(vec3(0., 1., 0.) - N * N.y); float th = dot(T, H), sn = max(0., 1. - th * th), k = 1. + uNight * .8;
    float grain = 1. + (.06 * (noise(q * vec2(.035, .42)) - .5) + .05 * (noise(q * vec2(.5, .11)) - .5)) * smoothstep(3.5, .8, px);
    float broad = pow(sn, 9.) * (.55 + .45 * max(dot(N, H), 0.)), tight = pow(sn, 70.) * pow(max(dot(N, H), 0.), 6.);
    vec3 deep = uCloth * mix(vec3(1.), uCloth / max(max(uCloth.r, max(uCloth.g, uCloth.b)), .05), .35);              // the folds keep their colour as they darken
    col = mix(deep * .74, uCloth * 1.12, smoothstep(.30, .95, dif)) * (.70 + .40 * dif);
    col += (uCloth * .85 + .035) * broad * .30 * k + (uCloth * .60 + .16) * tight * .22 * k; col *= weave * grain;
  }
  // the shade the sewing throws
  float c1 = cover(uv + L.xy * vec2(.05, .05) / uSheet * 1.2, 2.2), c2 = cover(uv + L.xy * .16 / uSheet, 4.);
  col *= 1. - uProg * (.26 * smoothstep(.02, .7, c1) + .13 * smoothstep(.0, .6, c2));
  col *= glow();
  vec2 b = uSheet * .5 - abs(vQ); float ed = min(b.x, b.y), aa = px * uK * 1.2, a = smoothstep(0., aa, ed), hem = ed - .16;
  if (uRound < .5) col *= 1. - .22 * exp(-hem * hem / .0003) + .08 * exp(-pow(hem + .03, 2.) / .0006);
  else { float rr = length(vQ / (uSheet * .5)); a = smoothstep(1., 1. - aa * 2. / uSheet.y, rr); col *= 1. - .5 * smoothstep(.9, 1., rr); }
  a *= uFade; gl_FragColor = vec4(srgb(col) * a, a);
}`;

// a page of the notebook, laid on the cloth
export const paperVert = `varying vec2 vU; varying vec3 vW; uniform float uTurn; void main(){ vU = uTurn > .5 ? vec2(1. - uv.y, uv.x) : uv; vec4 w = modelMatrix * vec4(position, 1.); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`;
export const paperFrag = /* glsl */`precision highp float; varying vec2 vU; uniform sampler2D uMap; uniform float uFade;
${NOISE}
${LIGHT}
void main(){ vec3 c = texture2D(uMap, vU).rgb; if (uNight > .001) c = mix(c, srgb(pow(c, vec3(2.2)) * glow()), uNight); gl_FragColor = vec4(c, 1.) * uFade; }`;

// ------------------------------------------------------------------------- shadow, line, pegs
export const wallVert = `varying vec2 vU; varying vec3 vW; void main(){ vU = uv; vec4 w = modelMatrix * vec4(position, 1.); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }`;
// fades to nothing exactly at the edge of its quad, so no border ever shows
export const shadowFrag = `precision highp float; varying vec2 vU; uniform vec2 uHalf; uniform float uSoft, uFade, uRound, uDark;
void main(){ vec2 c = (vU - .5) * 2.; float d; if (uRound > .5) d = (length(c) * (1. + uSoft) - 1.) / uSoft; else { vec2 p = abs(c * (uHalf + uSoft)) - uHalf; d = (length(max(p, 0.)) + min(max(p.x, p.y), 0.)) / uSoft; }
  float a = clamp(1. - d, 0., 1.); a = min(1., a) * a * a; gl_FragColor = vec4(0., 0., 0., a * uDark * uFade); }`;
export const lineFrag = `precision highp float; varying vec2 vU; uniform vec3 uCol; uniform float uLen, uFade;
${LIGHT}
void main(){ float v = (vU.y - .5) * 2.; float h = sqrt(max(0., 1. - v * v)); float t = fract(vU.x * uLen - v * .55); float g = .55 + .45 * smoothstep(0., .35, .5 - abs(t - .5)); float e = fwidth(v);
 float a = smoothstep(1., 1. - e, abs(v)); gl_FragColor = vec4(uCol * pow(glow(), vec3(.45)) * (.35 + .75 * h * (.6 - v * -.4)) * g * a, a) * uFade; }`;
export const pegFrag = `precision highp float; varying vec2 vU; uniform float uFade;
${LIGHT}
float box(vec2 p, vec2 b, float r){ vec2 d = abs(p) - b + r; return length(max(d, 0.)) + min(max(d.x, d.y), 0.) - r; }
void main(){ vec2 p = (vU - .5) * vec2(1., 3.); float e = fwidth(p.y); float w = .24 + .05 * p.y; float d = box(p, vec2(w, 1.32), .09);
 float grain = .92 + .08 * sin(p.x * 60. + sin(p.y * 4.) * 2.); vec3 c = vec3(.80, .60, .38) * grain * (.72 + .5 * sqrt(max(0., 1. - pow(p.x / .32, 2.))));
 c *= 1. - .55 * smoothstep(.035, .0, abs(p.x)) * step(p.y, .35); float sp = box(p - vec2(0., .28), vec2(.36, .07), .05); c = mix(c, vec3(.62, .64, .66) * (.6 + .6 * fract(p.x * 9.)), smoothstep(e, -e, sp));
 d = min(d, sp); float a = smoothstep(e, -e, d); gl_FragColor = vec4(c * pow(glow(), vec3(.45)) * a, a) * uFade; }`;

// the wooden hoop: two rings, the outer one split at the top and closed with a brass screw
export const hoopFrag = `precision highp float; precision highp int; varying vec2 vU; uniform vec2 uHalf; uniform float uFade;
${NOISE}
${LIGHT}
void main(){ vec2 p = (vU - .5) * 2.; float r = length(p); vec2 q = p * uHalf; float a = atan(p.y, p.x); float th = min(1., uHalf.x / 6.); float w = .17 * th / uHalf.y;
 float x = (1. - r) / w - .12; float e = fwidth(x); float v = x < 1. ? x * 2. - 1. : (x - 1.) / .55 * 2. - 1.; vec3 L = toLight();
 float al = smoothstep(0., e, x) * smoothstep(1.55, 1.55 - e, x); float dome = sqrt(max(0., 1. - v * v));
 vec2 n = normalize(q / (uHalf * uHalf)); vec3 N = normalize(vec3(-n * v * .8, dome + .25)); float d = max(dot(N, L), 0.);
 float g = noise(vec2(a * 46., v * 1.6)) * .5 + noise(vec2(a * 170., v * 4.)) * .3; vec3 c = mix(vec3(.80, .60, .36), vec3(.62, .41, .21), g) * (.42 + .72 * d); c += .10 * pow(d, 18.);
 c *= x < 1. ? 1. : .82; c *= 1. - .6 * exp(-pow((x - 1.) / .07, 2.));
 // the split at the top, held by two brass lugs and a screw
 float s = q.x / th, h = x * .17, e2 = fwidth(s); float slit = smoothstep(.02 + e2, .02, abs(s)) * step(x, 1.) * step(0., q.y); if (q.y < 0.) s = 9.; c = mix(c, vec3(.05), slit);
 vec2 g2 = vec2(abs(s) - .085, h - .085); float lug = max(abs(g2.x) - .034, abs(g2.y) - .062); vec3 brass = vec3(.86, .66, .30);
 c = mix(c, brass * (.55 + .6 * smoothstep(-.034, .02, -g2.x) + .35 * exp(-pow((h - .05) / .012, 2.))), smoothstep(e2, -e2, lug));
 float rod = max(abs(s) - .20, abs(h - .085) - .016); c = mix(c, brass * (.35 + .8 * smoothstep(.10, .072, h)) * (.8 + .2 * step(.5, fract(s * 60.))), smoothstep(e2, -e2, rod));
 float nut = max(abs(s - .20) - .035, abs(h - .085) - .045); c = mix(c, brass * (.45 + .75 * smoothstep(.13, .05, h)) * (.82 + .18 * step(.5, fract(h * 70.))), smoothstep(e2, -e2, nut));
 al = max(al, 0.); c = mix(c, srgb(pow(c, vec3(2.2)) * glow()), uNight);
 float under = smoothstep(2.3, 1.45, x) * step(1.5, x) * .45;
 vec4 o = vec4(c * al, al); o.a = max(o.a, under * smoothstep(0., .3, x));
 gl_FragColor = o * uFade; }`;
