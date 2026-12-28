import * as THREE from '../vendor/three.module.js';
import * as S from './shaders.js';
import { PAGES, STITCHES } from './pages.js';
import { monogram, monogramForm } from './monogram.js';

// The window is VH units high. Cloths hang PITCH windows apart; each one takes PER windows of scrolling, DWELL of them at rest.
const VH = 10, FOV = 26, D = VH / 2 / Math.tan(FOV * Math.PI / 360), PITCH = 1.2, PER = 1.45, DWELL = .28, MAXZ = 70;
const $ = (s, r = document) => r.querySelector(s), clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v)), mix = (a, b, t) => a + (b - a) * t, ease = t => t * t * (3 - 2 * t);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const canvas = $('#stage'), body = document.body, label = $('#label'), rail = $('#rail');
const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: false, powerPreference: 'high-performance' });
renderer.setClearColor(0, 0); renderer.sortObjects = true;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(FOV, 1, .02, 60);
let W = 1, H = 1, SH = 1, vw = 1, wide = true, time = 0;

export const index = await (await fetch('data/index.json')).json();
const blend = { transparent: true, depthTest: false, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor };
const mat = (vertexShader, fragmentShader, uniforms, over = blend) => new THREE.ShaderMaterial({ vertexShader, fragmentShader, uniforms, side: THREE.DoubleSide, ...over });
const plane = new THREE.PlaneGeometry(1, 1), blank = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1); blank.needsUpdate = true;
const quad = new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]);
const lights = { uLight: { value: new THREE.Vector3(-.45, .62, .75) }, uLamp: { value: new THREE.Vector3(0, 0, 1.5) }, uNight: { value: 0 }, uReach: { value: 4 } }, lightTo = lights.uLight.value.clone();
const mesh = (g, m, order) => { const o = new THREE.Mesh(g, m); o.frustumCulled = false; o.renderOrder = order; return o; };

// ---------------------------------------------------------------------------------------------- a piece of cloth
const bakeScene = new THREE.Scene(), bakeCam = new THREE.Camera(), opaque = { depthTest: false, depthWrite: false, blending: THREE.NoBlending };
class Cloth {
  constructor(seed, colour, o = {}) {
    this.o = o; this.size = new THREE.Vector2(1, 1);
    this.u = { ...lights, uTime: { value: 0 }, uWave: { value: 1 }, uPhase: { value: seed * 1.7 }, uSheet: { value: this.size }, uCloth: { value: new THREE.Color(colour) }, uCov: { value: blank }, uFold: { value: blank }, uProg: { value: 0 }, uLinen: { value: +!!o.linen }, uRound: { value: +!!o.round }, uK: { value: .004 }, uFade: { value: 1 } };
    this.fu = { uSheet: { value: this.size }, uCov: this.u.uCov, uSeed: { value: seed + 1 }, uDrape: { value: o.round ? .10 : o.linen ? .24 : .31 }, uTilt: { value: ((seed * 37 % 11) / 11 - .5) * .8 }, uPuck: { value: o.linen ? .5 : .72 } };
    this.mesh = mesh(new THREE.PlaneGeometry(1, 1, 56, 34), mat(S.clothVert, S.clothFrag, this.u), 1); this.fold = mesh(plane, mat(S.flatVert, S.foldFrag, this.fu, opaque), 0);
  }
  bake(cover) {                                                    // draw where the stitches are, then the folds and puckers that follow from it
    const { x, y } = this.size, a = x / y, k = n => a > 1 ? [n, Math.round(n / a)] : [Math.round(n * a), n];
    if (!this.cov || Math.abs(this.a - a) > .01) {
      this.cov?.dispose(); this.rt?.dispose(); this.a = a;
      this.cov = new THREE.WebGLRenderTarget(...k(1024), { depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter }); this.rt = new THREE.WebGLRenderTarget(...k(640), { depthBuffer: false, type: THREE.HalfFloatType });
      this.u.uCov.value = this.cov.texture; this.u.uFold.value = this.rt.texture;
    }
    for (const [o, t] of [[cover, this.cov], [this.fold, this.rt]]) { bakeScene.clear(); if (o) bakeScene.add(o); renderer.setRenderTarget(t); renderer.clear(); if (o) renderer.render(bakeScene, bakeCam); }
    renderer.setRenderTarget(null);
  }
  free() { this.cov?.dispose(); this.rt?.dispose(); this.mesh.geometry.dispose(); this.mesh.material.dispose(); this.fold.material.dispose(); }
}

// ---------------------------------------------------------------------------------------------- a page: cloth, stitches, and where each motif goes
class Page {
  constructor(def, i) {
    Object.assign(this, { def, i, prog: 0, want: 0, state: 'idle', mode: 'thread', photo: 0, hold: false, hi: 0, at: [], from: [], goal: [], fly: 1, stitch: { uHiCol: { value: -1 }, uHiKind: { value: -1 }, uHi: { value: 0 } } });
    this.m = def.compose ? { groups: [], layouts: [], threads: [], kinds: {}, w: 1, h: 1, cloth: def.cloth } : index[def.id]; this.rot = this.m.turn === 90;
    this.g = new THREE.Group(); this.g.visible = false; scene.add(this.g); this.y = -i * PITCH * VH; this.g.position.y = this.y;
  }
  get cloth() { return this.colour || this.def.cloth || this.m.cloth; }
  async load() {
    this.state = 'loading'; const id = this.src || this.def.id; let buf;
    if (this.def.compose) { const c = await monogram(this.want_ ||= { ...this.def.compose }, index); buf = c.buf; this.m = c.m; } else { this.m = index[id]; buf = await fetch(`data/${id}.bin`).then(r => { if (!r.ok) throw Error(r.status); return r.arrayBuffer(); }); }
    if (this.state !== 'loading') return;
    const m = this.m, d = this.def; this.rec = new Uint16Array(buf); this.at = [];
    const pal = new Float32Array(256 * 4), c = new THREE.Color(); m.threads.forEach((h, k) => { c.set(h); pal.set([c.r, c.g, c.b, 1], k * 4); }); this.pal = new THREE.DataTexture(pal, 256, 1, THREE.RGBAFormat, THREE.FloatType); this.pal.needsUpdate = true;
    this.mot = new THREE.DataTexture(new Float32Array(m.groups.length * 8), m.groups.length, 2, THREE.RGBAFormat, THREE.FloatType);
    const make = (from, n) => {
      const ge = new THREE.InstancedBufferGeometry(); ge.setIndex([0, 1, 2, 0, 2, 3]); ge.setAttribute('position', new THREE.BufferAttribute(quad, 3));
      const ib = new THREE.InstancedInterleavedBuffer(this.rec.subarray(from * 8, (from + n) * 8), 8, 1);
      ge.setAttribute('aSeg', new THREE.InterleavedBufferAttribute(ib, 4, 0)); ge.setAttribute('aInfo', new THREE.InterleavedBufferAttribute(ib, 4, 4)); ge.instanceCount = n; return ge;
    };
    this.sheet = new Cloth(this.i, this.cloth, { linen: d.linen, round: d.hoop }); if (d.hoop) this.back = new Cloth(this.i + 5, d.back); const u = this.sheet.u;
    const su = { ...u, ...this.stitch, uMot: { value: this.mot }, uPal: { value: this.pal }, uSpan: { value: Math.max(m.w, m.h) }, uGap: { value: m.sp }, uPx: { value: .01 }, uInkOn: { value: 1 } };
    this.inkU = { ...su, uProg: { value: 0 } }; this.thrU = { ...su, uFade: { value: 1 } }; const st = make(m.ink, m.stitches);
    this.ink = mesh(make(0, m.ink), mat(S.threadVert, S.threadFrag, this.inkU), 4); this.thr = mesh(st, mat(S.threadVert, S.threadFrag, this.thrU), 5);
    this.cover = mesh(st, mat(S.coverVert, S.coverFrag, { uMot: su.uMot, uSpan: su.uSpan, uGap: su.uGap, uSheet: u.uSheet, uGrain: { value: .01 } }, opaque), 0);
    const shade = (round, dark, order) => mesh(plane, mat(S.wallVert, S.shadowFrag, { uRound: { value: round }, uHalf: { value: new THREE.Vector2() }, uSoft: { value: 1 }, uDark: { value: dark }, uFade: u.uFade }), order);
    this.sh = shade(0, .32, 0); this.paperSh = shade(0, .45, 6); this.paperSh.material.uniforms.uFade = { value: 0 };
    this.paper = mesh(plane, mat(S.paperVert, S.paperFrag, { ...lights, uMap: { value: blank }, uTurn: { value: +this.rot }, uFade: { value: 0 } }), 7);
    this.rope = mesh(plane, mat(S.wallVert, S.lineFrag, { ...lights, uCol: { value: new THREE.Vector3(.86, .80, .68) }, uLen: { value: 100 }, uFade: u.uFade }), 8); this.pegs = [-.43, -.16, .16, .43].map(x => { const o = mesh(plane, mat(S.wallVert, S.pegFrag, { ...lights, uFade: u.uFade }), 9); o.userData.x = x; return o; });
    this.g.add(this.sh, this.sheet.mesh, this.ink, this.thr, this.paperSh, this.paper, this.rope, ...this.pegs);
    if (d.hoop) { this.back.mesh.renderOrder = .5; this.hoopSh = shade(1, .62, .8); this.hoop = mesh(plane, mat(S.wallVert, S.hoopFrag, { ...lights, uHalf: { value: new THREE.Vector2() }, uFade: u.uFade }), 6); this.g.add(this.back.mesh, this.hoopSh, this.hoop); }
    this.place(true); this.state = 'ready'; if (cur === this.i) tell(this);
  }
  place(now) {                                                     // choose the arrangement that suits the window, and send every motif to its place
    if (!this.sheet) return;
    const m = this.m, d = this.def, bx = d.hoop ? (wide ? [.02, .98, .025, .915] : [.02, .98, .09, .74]) : wide ? [.02, .98, .028, .972] : [.02, .98, 62 / H, 1 - (this.low = under(this)) / H];
    const bw = (bx[1] - bx[0]) * vw, bh = (bx[3] - bx[2]) * VH, oy = (1 - bx[2] - bx[3]) / 2 * VH, fit = l => Math.min(bw / l.w, bh / l.h), full = [vw * 1.06 + .4, VH * 1.075];
    let l = m.layouts.reduce((a, b) => fit(b) > fit(a) ? b : a); const home = this.mode !== 'thread' && this.def.views !== false; if (home) l = { w: this.rot ? m.h : m.w, h: this.rot ? m.w : m.h, at: m.groups.map(([x, y]) => this.rot ? [m.h - y, x, 90] : [x, y, 0]) };
    if (d.hoop) { const [cx, cy, w, h] = m.groups[0], pad = 1.17; l = { w: w * pad, h: h * pad, at: [[w * pad / 2, h * pad / 2, 0]] }; }
    const s = this.s = d.bleed && wide ? Math.max(fit(l), Math.min(vw * 1.015 / l.w, VH / l.h)) : fit(l), u = this.sheet.u; this.hw = l.w * s / 2; this.hh = l.h * s / 2;
    this.goal = l.at.map(([x, y, a, k = 1], j) => [m.groups[j][0], m.groups[j][1], (x - l.w / 2) * s, oy - (y - l.h / 2) * s, a * Math.PI / 180, k * s]);
    if (d.hoop) {                                                  // the round cloth sits in its hoop, on a satin tablecloth
      const a = this.hw * 1.02, b = Math.min(this.hh * 1.12, bh / 2 * .98); this.sheet.size.set(a * 2, b * 2); this.sheet.mesh.position.y = 0; for (const o of [this.ink, this.thr, this.sheet.mesh, this.hoop, this.hoopSh]) o.position.y = oy; this.goal.forEach(q => q[3] -= oy);
      this.hoop.scale.set(a * 2 * 1.03, b * 2 * 1.03, 1); this.hoop.material.uniforms.uHalf.value.set(a * 1.03, b * 1.03); const so = 1.5 / b; this.hoopSh.scale.set(a * 2 * (1 + so), b * 2 * (1 + so), 1); this.hoopSh.position.set(.18, oy - .34, 0); this.hoopSh.material.uniforms.uHalf.value.set(a, b); this.hoopSh.material.uniforms.uSoft.value = so;
      this.back.size.set(...full); this.back.mesh.scale.set(1, 1, 1); this.back.u.uK.value = s; this.back.bake(null);
    } else this.sheet.size.set(...full);
    u.uK.value = s; this.cover.material.uniforms.uGrain.value = this.sheet.size.x / 1024 * .8;
    const [cw, ch] = full, so = 1.1; this.sh.scale.set(cw + 2 * so, ch + 2 * so, 1); this.sh.position.set(.1, -.4, -.3); this.sh.material.uniforms.uHalf.value.set(cw / 2, ch / 2); this.sh.material.uniforms.uSoft.value = so;
    this.rope.scale.set(vw * 1.4, .05, 1); this.rope.position.set(0, ch / 2 + .012, 0); this.rope.material.uniforms.uLen.value = vw * 1.4 / .075;
    this.pegs.forEach((p, k) => { p.scale.set(.15, .45, 1); p.position.set(p.userData.x * vw, ch / 2 - .02, 0); p.rotation.z = (k % 2 ? -1 : 1) * .05; p.visible = wide || k === 0 || k === 3; });
    if (home) { const sc = [this.hw * 2, this.hh * 2]; this.paper.scale.set(...sc, 1); this.paper.position.set(0, oy, 0); this.paperSh.scale.set(sc[0] + 1, sc[1] + 1, 1); this.paperSh.position.set(.06, oy - .12, 0); this.paperSh.material.uniforms.uHalf.value.set(sc[0] / 2, sc[1] / 2); this.paperSh.material.uniforms.uSoft.value = .5; }
    this.from = this.at.length === this.goal.length ? this.at.map(q => [...q]) : this.goal; this.fly = now || !this.at.length || calm ? 1 : 0; this.settle(1);
  }
  settle(dt) {                                                     // move the motifs one step, and let the cloth pucker round their new places
    this.fly = Math.min(1, this.fly + dt / .75); const n = this.goal.length, d = this.mot.image.data;
    this.at = this.goal.map((q, i) => { const lag = n > 1 ? i / (n - 1) * .35 : 0, t = ease(clamp((this.fly - lag) / .65)), a = this.from[i]; return this.fly >= 1 ? q : q.map((v, j) => j === 4 ? a[4] + ((v - a[4] + 3 * Math.PI) % (2 * Math.PI) - Math.PI) * t : mix(a[j], v, t)); });
    this.at.forEach(([cx, cy, x, y, a, k], i) => { d.set([cx, cy, x, y], i * 4); d.set([Math.cos(a), Math.sin(a), k, 1], (n + i) * 4); });
    this.mot.needsUpdate = true; this.sheet.bake(this.cover);
  }
  free() {
    if (this.state === 'ready') { this.sheet.free(); this.back?.free(); this.back = null; this.pal.dispose(); this.mot.dispose(); for (const o of this.g.children) { if (o.geometry !== plane) o.geometry.dispose(); o.material.dispose(); } this.cover.material.dispose(); this.g.clear(); this.sheet = this.rec = null; this.at = []; this.g.visible = false; }
    this.state = 'idle'; if (!this.hold) this.prog = 0;
  }
  async setMode(mode) {
    this.mode = mode;
    if (mode !== 'thread') { const t = await new THREE.TextureLoader().loadAsync(`img/${this.def.id}_${mode}.webp`); if (this.mode !== mode || !this.sheet) return; t.colorSpace = THREE.NoColorSpace; t.anisotropy = 4; const u = this.paper.material.uniforms.uMap; if (u.value !== blank) u.value.dispose(); u.value = t; }
    this.place();
  }
  toCloth(px, py, g = 0) { const [cx, cy, x, y, a, k] = this.at[g], dx = px - cx, dy = py - cy, c = Math.cos(a), s = Math.sin(a); return [x + (dx * c - dy * s) * k, y - (dx * s + dy * c) * k + this.thr.position.y]; }
  hit(wx, wy, reach) {                                             // the stitch under a point of the cloth
    const r = this.rec, k = Math.max(this.m.w, this.m.h) / 65535; let best = 1e9, at = -1; wy -= this.thr.position.y;
    const Q = this.at.map(([cx, cy, x, y, a, s]) => { const u = (wx - x) / s, v = -(wy - y) / s, c = Math.cos(a), n = Math.sin(a); return [(cx + u * c + v * n) / k, (cy - u * n + v * c) / k, reach / s / k]; });
    for (let i = this.m.ink * 8; i < r.length; i += 8) {
      const [X, Y, R] = Q[r[i + 7]], x0 = r[i], y0 = r[i + 1], dx = r[i + 2] - x0, dy = r[i + 3] - y0; if (Math.abs(X - x0 - dx / 2) > R + Math.abs(dx) + 200 || Math.abs(Y - y0 - dy / 2) > R + Math.abs(dy) + 200) continue;
      const knot = (r[i + 5] >> 8) === 8, t = knot ? 0 : clamp(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy || 1)), ex = X - x0 - dx * t, ey = Y - y0 - dy * t; let d = (ex * ex + ey * ey) / (R * R); if (knot) d *= .1;
      if (d <= 1 && d <= best) { best = d; at = i; }
    }
    return at < 0 ? null : { kind: r[at + 5] >> 8, col: r[at + 5] & 255 };
  }
}
const pages = PAGES.filter(p => p.compose || index[p.id]).map((p, i) => new Page(p, i));

// ---------------------------------------------------------------------------------------------- the woven label in the corner
const fmt = n => n.toLocaleString('en-IN'), touch = matchMedia('(pointer: coarse)').matches; let more = false, tucked = innerWidth < innerHeight * 1.05, cur = 0, told = null;
function tell(p) {
  told = p; const d = p.def, m = p.m, kinds = Object.entries(m.kinds || {}).filter(([k, n]) => STITCHES[k] && n), shown = d.all ? kinds.filter(([k]) => m.cells[STITCHES[k].code]).sort((a, b) => STITCHES[a[0]].code - STITCHES[b[0]].code) : kinds.sort((a, b) => b[1] - a[1]).slice(0, 7);
  const views = d.views === false ? '' : `<div class="views" role="group" aria-label="Show"><button data-mode="thread">Stitches</button><button data-mode="ink">Ajji’s page</button>${d.noCol ? '' : '<button data-mode="col">Mom’s colours</button>'}</div>`;
  label.innerHTML = `<button class="tuck" aria-expanded="${!tucked}" title="${tucked ? 'Show' : 'Tuck away'}"><span class="no">${d.no || ''}</span><h2>${d.title}</h2></button><div class="body">
    ${d.text ? `<p class="text">${d.text}</p>` : ''}${d.compose ? monogramForm(p) : ''}${d.html || ''}
    ${d.hint ? `<p class="hint">${touch ? 'Scroll to sew. Pinch to see the threads.' : 'Scroll to sew. Ctrl + scroll to see the threads.'}</p>` : `<p class="count">${m.stitches ? fmt(m.stitches) + ' stitches' : ''}</p>`}${views}
    ${d.all ? `<div class="extra">${list(shown, true)}</div>` : d.hint ? '' : `<button class="more" aria-expanded="${more}">${more ? 'Fewer details' : 'Threads and stitches'}</button><div class="extra"${more ? '' : ' hidden'}>
      <div class="skeins" aria-label="Threads used">${m.threads.map((c, k) => `<button data-col="${k}" style="--c:${c}" aria-label="Thread ${c}"></button>`).join('')}</div>${list(shown)}
      <label class="sew"><span>Unpick</span><input type="range" min="0" max="1000" value="${p.prog * 1000}" aria-label="How much is sewn"><span>Sew</span></label></div>`}</div>`;
  label.classList.toggle('tucked', tucked); label.classList.toggle('opening', !!d.hint); press(p); p.range = $('input[type=range]', label);
  if (!wide && !d.hoop) for (const q of pages) if (q.sheet && q.low !== under(q)) q.place();
}
const under = p => !wide && told === p && !tucked ? Math.min(label.offsetHeight + 24, H * .58) : 112;      // on a phone the cloth makes room for an open label
const list = (a, all) => `<ul class="kinds${all ? ' all' : ''}" aria-label="Stitches used">${a.map(([k, n]) => `<li><button data-kind="${STITCHES[k].code}" title="${STITCHES[k].how}">${STITCHES[k].name}<i>${fmt(n)}</i></button></li>`).join('')}</ul>`;
function press(p) { label.querySelectorAll('[data-mode]').forEach(b => b.setAttribute('aria-pressed', b.dataset.mode === p.mode)); label.querySelectorAll('[data-variant]').forEach(b => b.setAttribute('aria-pressed', b.dataset.variant === (p.src || p.def.id))); label.querySelectorAll('[data-kind],[data-col]').forEach(b => b.setAttribute('aria-pressed', !!p.pin && (p.pin.kind === +b.dataset.kind || p.pin.col === +b.dataset.col))); }
const resew = p => { p.free(); p.hold = false; p.prog = 0; p.load(); };
label.addEventListener('click', e => {
  const b = e.target.closest('button'), p = told; if (!b || !p) return; const d = b.dataset;
  if (b.classList.contains('tuck')) { tucked = !tucked; tell(p); }
  if (b.classList.contains('more')) { more = !more; tell(p); }
  if (d.variant) { p.src = d.variant; resew(p); }
  if (d.set) { const [k, v] = d.set.split(':'); p.want_[k] = v; if (k === 'cloth') p.colour = v; resew(p); }
  if (d.mode) { leave(); p.setMode(d.mode); }
  if (d.kind) { const at = p.m.cells?.[d.kind]; if (at) { flyTo(p, at[0], at[1], p.m.w / 4.4); return; } }
  if (d.kind || d.col) { const f = d.kind ? { kind: +d.kind } : { col: +d.col }, same = p.pin && p.pin.kind === f.kind && p.pin.col === f.col; p.pin = same ? null : f; focusOn(p, p.pin); }
  press(p);
});
for (const [ev, on] of [['pointerover', 1], ['pointerout', 0]]) label.addEventListener(ev, e => { const b = e.target.closest('[data-kind],[data-col]'); if (!b || e.pointerType !== 'mouse' || told.m.cells) return; focusOn(told, on ? (b.dataset.kind ? { kind: +b.dataset.kind } : { col: +b.dataset.col }) : told.pin); });
label.addEventListener('input', e => { const p = told; if (e.target.type === 'range') { p.hold = true; p.prog = e.target.value / 1000; } if (e.target.name === 'letters') { const v = e.target.value.toUpperCase().replace(/[^A-Z]/g, ''); e.target.value = v; clearTimeout(p.wait); p.wait = setTimeout(() => { p.want_.letters = v || 'A'; p.free(); p.hold = false; p.prog = 0; p.keep = true; p.load(); }, 260); } });
function focusOn(p, f) { p.hiTo = f ? 1 : 0; if (f) { p.stitch.uHiCol.value = f.col ?? -1; p.stitch.uHiKind.value = f.kind ?? -1; } }

// ---------------------------------------------------------------------------------------------- scrolling and zooming
const view = { z: 1, x: 0, y: 0 }, to = { z: 1, x: 0, y: 0 }; let near = false, slow = 0, ratio = Math.min(devicePixelRatio, 2), vel = 0, lastY = 0;
const fromScroll = s => { const u = s / SH, i = Math.round(u / PER), r = u - i * PER; return i + Math.sign(r) * Math.max(0, Math.abs(r) - DWELL / 2) / (PER - DWELL); };
const toScroll = f => { const i = Math.round(f), g = f - i; return (i * PER + (Math.abs(g) < 1e-4 ? 0 : Math.sign(g) * (DWELL / 2 + Math.abs(g) * (PER - DWELL)))) * SH; };
const home = () => -clamp(fromScroll(scrollY), 0, pages.length - 1) * PITCH * VH;
function resize() {
  const w = innerWidth, h = innerHeight; if (w !== W || Math.abs(h - SH) > 130) { const f = near ? cur : fromScroll(scrollY); SH = h; rail.style.height = `${((pages.length - 1) * PER + 1) * SH}px`; if (W > 1) scrollTo(0, toScroll(f)); }
  W = w; H = h; vw = VH * W / H; wide = W / H > 1.05; renderer.setPixelRatio(ratio); renderer.setSize(W, H, false); camera.aspect = W / H; camera.updateProjectionMatrix(); body.classList.toggle('narrow', !wide);
  pages.forEach(p => p.place(true)); if (!near) view.x = to.x = 0;
}
const world = (cx, cy, v = view) => { const h = VH / v.z; return [v.x + (cx / W - .5) * h * W / H, (near ? v.y : home()) + (.5 - cy / H) * h]; };
function come() { if (near) return; near = true; view.x = to.x = 0; view.y = to.y = home(); view.z = to.z = 1; body.classList.add('zoomed'); }
function zoomAt(cx, cy, k) {                                        // the point under the cursor stays under the cursor
  if (!near) { if (k <= 1) return; come(); }
  const z = clamp(to.z * k, 1, MAXZ), [wx, wy] = world(cx, cy, to), h = VH / z; to.z = z; to.x = wx - (cx / W - .5) * h * W / H; to.y = wy - (.5 - cy / H) * h; hold();
}
function hold() { const e = 1 - 1 / to.z, x = vw / 2 * e, y = VH / 2 * e; to.x = clamp(to.x, -x, x); to.y = clamp(to.y, -(pages.length - 1) * PITCH * VH - y, y); }
function pan(dx, dy) { const h = VH / to.z / H; to.x += dx * h; to.y -= dy * h; hold(); }
function flyTo(p, px, py, across) { const [x, y] = p.toCloth(px, py); come(); to.x = x; to.y = p.y + y; to.z = clamp(VH * Math.min(1, W / H * .75) / (across * p.s), 1.2, MAXZ); hold(); }
function leave() { if (!near) return; to.z = 1; to.x = 0; to.y = p0(); hold(); $('#tip').hidden = true; }
const p0 = () => -clamp(Math.round(-to.y / PITCH / VH), 0, pages.length - 1) * PITCH * VH;
addEventListener('wheel', e => {
  const u = e.deltaMode ? 30 : 1;
  if (e.ctrlKey || e.metaKey) { e.preventDefault(); if (dlg.hidden) zoomAt(e.clientX, e.clientY, Math.exp(-clamp(e.deltaY * u, -140, 140) * .0055)); return; }
  if (!near || !dlg.hidden) return; const s = e.target.closest?.('#label .body'); if (s && s.scrollHeight > s.clientHeight + 2) return;
  e.preventDefault(); e.shiftKey && !e.deltaX ? pan(e.deltaY * u, 0) : pan(e.deltaX * u, e.deltaY * u);
}, { passive: false });
const ptr = new Map(); let pinch = 0, touched = 0;
canvas.addEventListener('pointerdown', e => { ptr.set(e.pointerId, [e.clientX, e.clientY]); pinch = 0; if (near) canvas.setPointerCapture(e.pointerId); lampTo(e); });
addEventListener('pointermove', e => {
  lightTo.set((e.clientX / W - .5) * 1.5, (.5 - e.clientY / H) * 1.3 + .25, .72); if (e.pointerType === 'mouse' || ptr.size === 1) lampTo(e);
  const q = ptr.get(e.pointerId); if (!q) { if (e.target === canvas) tip(e.clientX, e.clientY); else $('#tip').hidden = true; return; }
  const dx = e.clientX - q[0], dy = e.clientY - q[1]; ptr.set(e.pointerId, [e.clientX, e.clientY]);
  if (ptr.size === 2) { const [a, b] = [...ptr.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) zoomAt((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, d / pinch); pinch = d; }
  if (near) pan(-dx / ptr.size, -dy / ptr.size);
});
const up = e => { ptr.delete(e.pointerId); pinch = 0; }; addEventListener('pointerup', up); addEventListener('pointercancel', up);
// iOS and Android would zoom the whole page with two fingers; the cloth takes that gesture instead
canvas.addEventListener('touchmove', e => { if (e.touches.length > 1) e.preventDefault(); }, { passive: false }); addEventListener('gesturestart', e => e.preventDefault());
addEventListener('keydown', e => {
  if (e.target.matches?.('input')) return; const k = e.key;
  if (k === 'Escape') { closeIndex(); leave(); } if (k === 'l' || k === 'L') setLamp(!nightTo); if (k === 'i' || k === 'I') { tucked = !tucked; tell(told); }
  if (k === '+' || k === '=') zoomAt(W / 2, H / 2, 1.5); if (k === '-') zoomAt(W / 2, H / 2, 1 / 1.5);
  const a = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[k]; if (!a || e.ctrlKey || e.altKey || e.metaKey) return;
  if (near) { e.preventDefault(); pan(a[0] * W * .12, a[1] * H * .12); } else if (a[0]) { e.preventDefault(); go(clamp(cur + a[0], 0, pages.length - 1)); }
});
const go = (i, jump) => scrollTo({ top: i * PER * SH, behavior: calm || jump ? 'auto' : 'smooth' });
$('#out').onclick = leave; $('#in').onclick = () => zoomAt(W / 2, H / 2, 1.8); $('#less').onclick = () => zoomAt(W / 2, H / 2, 1 / 1.8);
let tipT = 0; const NAME = Object.fromEntries(Object.values(STITCHES).map(s => [s.code, s]));
function tip(cx, cy) {
  const el = $('#tip'); if (!near || view.z < 2) { el.hidden = true; return; } if (performance.now() - tipT < 40) return; tipT = performance.now(); const p = pages[cur]; if (!p.rec || p.photo > .5) return;
  const [x, y] = world(cx, cy), h = p.hit(x, y - p.y, 7 * p.s), s = h && NAME[h.kind]; el.hidden = !s; if (!s) return;
  el.innerHTML = `<b style="--c:${p.m.threads[h.col]}"></b><span>${s.name}<i>${s.how}</i></span>`; el.style.transform = `translate(${Math.min(cx + 18, W - 300)}px,${Math.min(cy + 18, H - 90)}px)`;
}

// ---------------------------------------------------------------------------------------------- lamplight
let night = 0, nightTo = 0, byHand = false; const lampPx = [.5, .4], lampAt = [.5, .4]; let lampMoved = -1e9;
function lampTo(e) { lampPx[0] = e.clientX / W; lampPx[1] = e.clientY / H; lampMoved = performance.now(); }
function setLamp(on, hand = true) { nightTo = +on; if (hand) byHand = true; $('#lamp').setAttribute('aria-pressed', !!on); body.classList.toggle('night', !!on); }
$('#lamp').onclick = () => setLamp(!nightTo);

// ---------------------------------------------------------------------------------------------- index of all the pages
const dlg = $('#index'); dlg.innerHTML = `<h2>All the pages</h2><div>${pages.map(p => `<button data-i="${p.i}"><span><img loading="lazy" src="img/${p.def.thumb || p.def.id}_thumb.webp" alt=""></span>${p.def.title}</button>`).join('')}</div>`;
const closeIndex = () => { dlg.hidden = true; $('#menu').setAttribute('aria-expanded', false); };
$('#menu').onclick = () => { leave(); dlg.hidden = !dlg.hidden; $('#menu').setAttribute('aria-expanded', !dlg.hidden); };
dlg.addEventListener('click', e => { const b = e.target.closest('[data-i]'); if (b) { closeIndex(); near = false; view.z = to.z = 1; body.classList.remove('zoomed'); go(+b.dataset.i, true); } });

// ---------------------------------------------------------------------------------------------- every frame
let last = performance.now(), shown = -1;
function frame(now) {
  requestAnimationFrame(frame); const gap = now - last, dt = Math.min(.05, gap / 1000), real = Math.min(.3, gap / 1000); last = now;
  if (gap < 120 && document.hasFocus()) { slow = mix(slow, gap > 28 ? 1 : 0, .02); if (slow > .6 && ratio > 1.25) { ratio -= .25; slow = 0; resize(); } }   // a slower machine gets fewer pixels, not fewer stitches
  time += dt * (calm ? 0 : 2);
  const e = 1 - Math.exp(-dt * 14); if (near) { const z0 = view.z; view.z *= Math.pow(to.z / view.z, e); const q = Math.abs(to.z - z0) > 1e-4 ? (1 / view.z - 1 / z0) / (1 / to.z - 1 / z0) : e; view.x = mix(view.x, to.x, q); view.y = mix(view.y, to.y, q); }
  if (near) { const s = toScroll(clamp(-view.y / PITCH / VH, 0, pages.length - 1)); if (Math.abs(s - scrollY) >= 1) scrollTo(0, s); if (to.z === 1 && view.z < 1.003) { near = false; view.z = 1; body.classList.remove('zoomed'); } }
  const z = near ? view.z : 1, cy = near ? view.y : home(), cx = near ? view.x : 0, f = clamp(-cy / PITCH / VH, 0, pages.length - 1); vel = mix(vel, Math.abs(cy - lastY) / VH / Math.max(dt, .001), .12); lastY = cy;
  camera.position.set(cx, cy, D / z); camera.near = camera.position.z * .2; camera.far = camera.position.z * 3 + 5; camera.updateProjectionMatrix();
  lights.uLight.value.lerp(lightTo, 1 - Math.exp(-dt * 6));
  cur = Math.round(f); if (shown !== cur) { shown = cur; const p = pages[cur], c = new THREE.Color(p.def.back || p.cloth); body.style.setProperty('--cloth', '#' + c.getHexString()); tell(p); try { history.replaceState(null, '', '#' + p.def.id); } catch { } if (!byHand || p.def.night) setLamp(!!p.def.night, false); }
  // the lamp: it follows the pointer, wanders if left alone, and never burns quite steadily
  night = mix(night, nightTo, 1 - Math.exp(-dt * 5)); lights.uNight.value = night < .002 ? 0 : night;
  if (night > .002) {
    const idle = clamp((now - lampMoved - 3500) / 2500), t = time * .22, tx = mix(lampPx[0], .5 + .3 * Math.sin(t), idle), ty = mix(lampPx[1], .45 + .2 * Math.sin(t * 1.7 + 1), idle), k = 1 - Math.exp(-dt * 10); lampAt[0] = mix(lampAt[0], tx, k); lampAt[1] = mix(lampAt[1], ty, k);
    const h = VH / z, fl = calm ? 1 : 1 + .035 * Math.sin(time * 6.1) + .03 * Math.sin(time * 9.7 + 2) + .02 * Math.sin(time * 15.1); lights.uLamp.value.set(cx + (lampAt[0] - .5) * h * W / H, cy + (.5 - lampAt[1]) * h, h * .16); lights.uReach.value = h * .40 * fl; $('#flame').style.transform = `translate(${lampAt[0] * W}px,${lampAt[1] * H}px) scale(${1 + (fl - 1) * 2})`;
  }
  const still = 1 - clamp((z - 1.15) / 1.6);
  for (const p of pages) {
    const d = Math.abs(p.i - f);
    if (d < 1.4 && p.state === 'idle') p.load().catch(err => { console.error(p.def.id, err); p.state = 'failed'; setTimeout(() => p.state = 'idle', 3000); }); if (d > 2.6 && p.state !== 'idle') p.free();
    const vis = p.state === 'ready' && d < .5 / z / PITCH + .56; p.g.visible = vis; if (!vis) { if (d >= 1.05 && !p.hold) p.prog = 0; continue; }
    if (p.fly < 1) p.settle(real);
    if (!p.hold) { p.want = d < .55 ? 1 : 0; const r = real / (p.def.secs || 3.5); p.prog += clamp(p.want - p.prog, -r * 2.5, r); if (p.range && told === p) p.range.value = p.prog * 1000; }
    const th = p.mode === 'thread', u = p.sheet.u, pu = p.paper.material.uniforms; p.photo = mix(p.photo, !th && pu.uMap.value !== blank && p.fly > .7 ? 1 : th && p.photo < .01 ? 0 : 0, 1 - Math.exp(-dt * 12)); p.hi = mix(p.hi, p.hiTo || 0, 1 - Math.exp(-dt * 18));
    u.uTime.value = time; u.uWave.value = (calm ? .3 : .8 + Math.min(vel, 3) * .5) * still * (p.def.hoop ? .12 : p.def.linen ? .7 : 1); p.stitch.uHi.value = p.hi * .93; p.thrU.uPx.value = VH / z / H / renderer.getPixelRatio();
    if (p.back) { p.back.u.uTime.value = time; p.back.u.uWave.value = u.uWave.value * 6; }
    // the pattern is traced on first, then worked over
    p.inkU.uProg.value = clamp(p.prog * 4.2); u.uProg.value = clamp((p.prog - .16) / .84); p.inkU.uInkOn.value = (1 - clamp((p.prog - .72) / .28) * .75) * (1 - p.photo) * (p.def.inkOff ? 0 : 1); p.thrU.uFade.value = 1 - p.photo; p.ink.visible = p.inkU.uInkOn.value > .01; p.thr.visible = p.photo < .99; p.paper.visible = p.paperSh.visible = p.photo > .01; pu.uFade.value = p.paperSh.material.uniforms.uFade.value = p.photo;
  }
  if (near) $('#mag').textContent = '×' + (z < 10 ? z.toFixed(1) : Math.round(z));
  renderer.render(scene, camera);
}
addEventListener('resize', resize); resize();
const start = pages.findIndex(p => '#' + p.def.id === location.hash); if (start > 0) go(start, true);
window.__book = { renderer, scene, camera, pages, view, to, leave, go, zoomAt, resize, lights, setLamp, get cur() { return cur; } };
requestAnimationFrame(frame); body.classList.add('ready');
