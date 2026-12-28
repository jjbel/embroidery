import * as THREE from '../vendor/three.module.js';
import { threadVert, threadFrag, clothVert, clothFrag, wallVert, shadowFrag, lineFrag, pegFrag, hoopFrag } from './shaders.js';
import { PAGES, STITCHES } from './pages.js';

const VH = 10, FOV = 26, D = VH / 2 / Math.tan(FOV * Math.PI / 360), PITCH = 1.24, U = .01;
const $ = (s, r = document) => r.querySelector(s), clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v)), mix = (a, b, t) => a + (b - a) * t;
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
const canvas = $('#stage'), body = document.body;
const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: false, powerPreference: 'high-performance' });
renderer.setClearColor(0, 0); renderer.sortObjects = true;
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(FOV, 1, .02, 60);
const light = new THREE.Vector3(-.45, .62, .75), lightTo = light.clone();
let W = 1, H = 1, wide = true, time = 0;

const index = await (await fetch('data/index.json')).json();
const blend = { transparent: true, depthTest: false, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor };
const mat = (vertexShader, fragmentShader, uniforms) => new THREE.ShaderMaterial({ vertexShader, fragmentShader, uniforms, side: THREE.DoubleSide, ...blend });
const plane = new THREE.PlaneGeometry(1, 1), blank = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1); blank.needsUpdate = true;
const quad = new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]);

class Page {
  constructor(def, i) {
    Object.assign(this, { def, i, m: index[def.id], prog: 0, want: 0, state: 'idle', mode: 'thread', photo: 0, hold: false, hi: 0 });
    this.rot = !!def.rot; this.dw = this.rot ? this.m.h : this.m.w; this.dh = this.rot ? this.m.w : this.m.h;
    this.g = new THREE.Group(); this.g.visible = false; if (this.rot) this.g.rotation.z = -Math.PI / 2;
    const c = new THREE.Color(def.cloth || this.m.cloth), pal = Array.from({ length: 32 }, (_, k) => new THREE.Color(this.m.threads[k] || '#888'));
    this.u = {
      uTime: { value: 0 }, uWave: { value: 1 }, uUnit: { value: U }, uSize: { value: new THREE.Vector2(this.m.w, this.m.h) }, uHang: { value: +this.rot }, uRot: { value: +this.rot }, uPhase: { value: new THREE.Vector2(i * 1.7, 0) },
      uCloth: { value: c }, uLight: { value: light }, uCov: { value: blank }, uPhoto: { value: blank }, uPhotoOn: { value: 0 }, uProg: { value: 0 }, uInkOn: { value: 1 }, uLinen: { value: +!!def.linen }, uRound: { value: +!!def.hoop }, uShade: { value: 1 }, uFade: { value: 1 },
      uPal: { value: pal }, uSpan: { value: Math.max(this.m.w, this.m.h) }, uGap: { value: this.m.sp }, uPx: { value: 1 }, uHiCol: { value: -1 }, uHiKind: { value: -1 }, uHi: { value: 0 },
    };
    this.top = new THREE.Group(); scene.add(this.g, this.top);
  }
  place() {                                                        // fit the cloth into its part of the window
    const vw = VH * W / H, bx = this.def.full ? (wide ? [.11, .89, .10, .84] : [.07, .93, .10, .78]) : wide ? [.315, .965, .075, .925] : [.04, .96, .075, .70];
    const bw = (bx[1] - bx[0]) * vw, bh = (bx[3] - bx[2]) * VH, s = Math.min(bw / (this.dw * U), bh / (this.dh * U));
    this.s = s; this.x = (bx[0] + bx[1] - 1) / 2 * vw; this.y = -this.i * PITCH * VH + (1 - bx[2] - bx[3]) / 2 * VH;
    this.g.scale.setScalar(s); this.g.position.set(this.x, this.y, 0);
    const hw = this.dw * U * s / 2, hh = this.dh * U * s / 2;
    if (this.hoop) { const k = 1.135; this.hoop.scale.set(hw * 2 * k, hh * 2 * k, 1); this.hoop.position.set(this.x, this.y, 0); this.hoop.material.uniforms.uHalf.value.set(hw * k, hh * k); }
    if (this.sh) {
      const soft = this.def.hoop ? 1.5 : .55; this.sh.scale.set(2 * (hw + soft), 2 * (hh + soft), 1); this.sh.position.set(this.x + .16, this.y - .22, -.35); this.sh.material.uniforms.uHalf.value.set(hw, hh); this.sh.material.uniforms.uSoft.value = soft;
      this.rope.scale.set(vw * 1.3, .05, 1); this.rope.position.set(0, this.y + hh + .012, 0); this.rope.material.uniforms.uLen.value = vw * 1.3 / .075;
      this.pegs.forEach((p, k) => { p.scale.set(.15, .45, 1); p.position.set(this.x + (k ? 1 : -1) * hw * .86, this.y + hh - .02, 0); p.rotation.z = (k ? -1 : 1) * .05; });
    }
  }
  async load() {
    this.state = 'loading'; const id = this.src || this.def.id; this.m = index[id]; this.m.threads.forEach((c, k) => this.u.uPal.value[k].set(c));
    const [buf, cov] = await Promise.all([fetch(`data/${id}.bin`).then(r => r.arrayBuffer()), new THREE.TextureLoader().loadAsync(`data/${id}.cov.png`)]);
    if (this.state !== 'loading') return;
    cov.flipY = false; cov.generateMipmaps = true; cov.minFilter = THREE.LinearMipmapLinearFilter; cov.colorSpace = THREE.NoColorSpace; this.u.uCov.value = cov;
    this.rec = new Uint16Array(buf);
    const make = (from, n) => {
      const ge = new THREE.InstancedBufferGeometry(); ge.setIndex([0, 1, 2, 0, 2, 3]); ge.setAttribute('position', new THREE.BufferAttribute(quad, 3));
      const ib = new THREE.InstancedInterleavedBuffer(this.rec.subarray(from * 8, (from + n) * 8), 8, 1);
      ge.setAttribute('aSeg', new THREE.InterleavedBufferAttribute(ib, 4, 0)); ge.setAttribute('aInfo', new THREE.InterleavedBufferAttribute(ib, 4, 4)); ge.instanceCount = n;
      return ge;
    };
    const seg = this.rot ? [70, 44] : [44, 70];
    this.cloth = new THREE.Mesh(new THREE.PlaneGeometry(1, 1, ...seg), mat(clothVert, clothFrag, this.u));
    this.inkU = { ...this.u, uProg: { value: 0 } }; this.thrU = { ...this.u, uFade: { value: 1 } };
    this.ink = new THREE.Mesh(make(0, this.m.ink), mat(threadVert, threadFrag, this.inkU));
    this.thr = new THREE.Mesh(make(this.m.ink, this.m.stitches), mat(threadVert, threadFrag, this.thrU));
    this.u.uRound.value = +!!this.def.hoop;
    this.sh = new THREE.Mesh(plane, mat(wallVert, shadowFrag, {
      uRound: this.u.uRound, uHalf: { value: new THREE.Vector2() }, uSoft: { value: 1 }, uFade: this.u.uFade }));
    this.rope = new THREE.Mesh(plane, mat(wallVert, lineFrag, { uCol: { value: new THREE.Vector3(.86, .80, .68) }, uLen: { value: 100 }, uFade: this.u.uFade }));
    this.pegs = [0, 1].map(() => new THREE.Mesh(plane, mat(wallVert, pegFrag, { uFade: this.u.uFade })));
    [this.sh, this.cloth, this.ink, this.thr, this.rope, ...this.pegs].forEach((o, k) => { o.frustumCulled = false; o.renderOrder = k; });
    this.g.add(this.cloth, this.ink, this.thr); this.top.add(this.sh, ...(this.def.hoop ? [] : [this.rope, ...this.pegs]));
    if (this.def.hoop) { this.hoop = new THREE.Mesh(plane, mat(wallVert, hoopFrag, { uHalf: { value: new THREE.Vector2() }, uLight: this.u.uLight, uFade: this.u.uFade })); this.hoop.frustumCulled = false; this.hoop.renderOrder = 9; this.top.add(this.hoop); }
    this.place(); this.state = 'ready';
  }
  free() {
    if (this.state !== 'ready') { this.state = 'idle'; return; }
    for (const o of [...this.g.children, ...this.top.children]) { if (o.geometry !== plane) o.geometry.dispose(); o.material.dispose(); }
    this.g.clear(); this.top.clear(); if (this.u.uCov.value !== blank) this.u.uCov.value.dispose(); this.u.uCov.value = blank; this.rec = null; this.state = 'idle'; this.prog = this.hold ? this.prog : 0;
  }
  async setMode(mode) {
    this.mode = mode; if (mode === 'thread') return;
    const t = await new THREE.TextureLoader().loadAsync(`img/${this.def.id}_${mode}.webp`); t.colorSpace = THREE.NoColorSpace; t.anisotropy = 4;
    if (this.mode === mode) this.u.uPhoto.value = t;
  }
  toPage(x, y) {                                                   // world -> page px
    const p = this.g.worldToLocal(new THREE.Vector3(x, y, 0)); return [p.x / U + this.m.w / 2, this.m.h / 2 - p.y / U];
  }
  hit(px, py, reach) {
    const r = this.rec, k = Math.max(this.m.w, this.m.h) / 65535, X = px / k, Y = py / k, R = reach / k; let best = R * R, at = -1;
    for (let i = this.m.ink * 8; i < r.length; i += 8) {
      const x0 = r[i], y0 = r[i + 1], dx = r[i + 2] - x0, dy = r[i + 3] - y0; if (Math.abs(X - x0 - dx / 2) > R + Math.abs(dx) + 200 || Math.abs(Y - y0 - dy / 2) > R + Math.abs(dy) + 200) continue;
      const knot = (r[i + 5] >> 8) === 8, t = knot ? 0 : clamp(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy || 1)), ex = X - x0 - dx * t, ey = Y - y0 - dy * t; let d = ex * ex + ey * ey; if (knot) d *= .1;
      if (d <= best) { best = d; at = i; }
    }
    return at < 0 ? null : { kind: r[at + 5] >> 8, col: r[at + 5] & 255 };
  }
}
const pages = PAGES.filter(p => index[p.id]).map((p, i) => new Page(p, i));

// ---------------------------------------------------------------------------------------------- the words beside each cloth
const fmt = n => n.toLocaleString('en-IN');
$('#pages').innerHTML = pages.map(p => {
  const d = p.def, kinds = Object.entries(p.m.kinds).sort((a, b) => b[1] - a[1]).filter(([k]) => STITCHES[k]);
  if (d.full) return `<section id="${d.id}" class="full" aria-label="${d.title}">${d.html || ''}</section>`;
  return `<section id="${d.id}"><div class="note"><p class="no">${d.no || ''}</p><h2>${d.title}</h2>${d.text ? `<p class="text">${d.text}</p>` : ''}
    <p class="count">${fmt(p.m.stitches)} stitches</p>
    <ul class="kinds${d.all ? ' all' : ''}" aria-label="Stitches used">${(d.all ? kinds.filter(([k]) => p.m.cells[STITCHES[k].code]).sort((a, b) => STITCHES[a[0]].code - STITCHES[b[0]].code) : kinds.slice(0, 6)).map(([k, n]) => `<li><button data-kind="${STITCHES[k].code}" title="${STITCHES[k].how}">${STITCHES[k].name}<i>${fmt(n)}</i></button></li>`).join('')}</ul>
    <div class="skeins" aria-label="Threads used">${p.m.threads.map((c, k) => `<button data-col="${k}" style="--c:${c}" aria-label="Thread ${c}"></button>`).join('')}</div>
    <label class="sew"><span>Unpick</span><input type="range" min="0" max="1000" value="0" aria-label="How much is sewn"><span>Sew</span></label>
    ${d.views === false ? '' : `<div class="views" role="group" aria-label="Show"><button data-mode="ink">Ajji’s ink</button><button data-mode="col">Mom’s colours</button><button data-mode="thread" aria-pressed="true">Stitches</button></div>`}
  </div></section>`;
}).join('');
pages.forEach(p => {
  const el = p.el = document.getElementById(p.def.id); p.range = $('input', el);
  el.addEventListener('click', e => {
    const b = e.target.closest('button'); if (!b) return;
    if (b.dataset.variant) { p.src = b.dataset.variant; el.querySelectorAll('[data-variant]').forEach(x => x.setAttribute('aria-pressed', x === b)); p.free(); p.prog = 0; p.load(); return; }
    if (b.dataset.mode) { p.setMode(b.dataset.mode); el.querySelectorAll('[data-mode]').forEach(x => x.setAttribute('aria-pressed', x === b)); }
    for (const k of ['kind', 'col']) if (b.dataset[k]) {
      const on = b.getAttribute('aria-pressed') !== 'true'; el.querySelectorAll('[data-kind],[data-col]').forEach(x => x.removeAttribute('aria-pressed')); if (on) b.setAttribute('aria-pressed', 'true');
      p.pin = on ? { [k]: +b.dataset[k] } : null; focusOn(p, p.pin);
      const at = k === 'kind' && p.m.cells?.[b.dataset.kind]; if (at) { p.pin = null; focusOn(p, null); b.removeAttribute('aria-pressed'); flyTo(p, at[0], at[1], p.m.w / 4.6); }
    }
  });
  for (const k of ['kind', 'col']) el.querySelectorAll(`[data-${k}]`).forEach(b => { b.addEventListener('pointerenter', e => e.pointerType === 'mouse' && focusOn(p, { [k]: +b.dataset[k] })); b.addEventListener('pointerleave', () => focusOn(p, p.pin)); });
  p.range?.addEventListener('input', () => { p.hold = true; p.want = p.prog = p.range.value / 1000; });
});
function focusOn(p, f) { p.hiTo = f ? 1 : 0; if (f) { p.u.uHiCol.value = f.col ?? -1; p.u.uHiKind.value = f.kind ?? -1; } }

// ---------------------------------------------------------------------------------------------- scroll, zoom, pan
const view = { z: 1, x: 0, y: 0 }, to = { z: 1, x: 0, y: 0 }; let zoomed = null, cur = 0, vel = 0, lastScroll = scrollY;
let slow = 0, ratio = Math.min(devicePixelRatio, 2);
const camHome = () => -scrollY / H * VH;
function resize() {
  W = innerWidth; H = innerHeight; wide = W / H > 1.05; renderer.setPixelRatio(ratio); renderer.setSize(W, H, false); camera.aspect = W / H; camera.updateProjectionMatrix(); body.classList.toggle('narrow', !wide);
  pages.forEach(p => p.place()); if (!zoomed) { view.x = to.x = 0; }
}
const world = (cx, cy, v = view) => { const h = VH / v.z; return [v.x + (cx / W - .5) * h * W / H, (zoomed ? v.y : camHome()) + (.5 - cy / H) * h]; };
function enter(p, cx, cy, z) { zoomed = p; view.x = 0; view.y = camHome(); view.z = 1; to.x = 0; to.y = view.y; to.z = 1; body.classList.add('zoomed'); zoomAt(cx, cy, z); }
function flyTo(p, px, py, across) {                                  // show `across` page px, centred on px, py
  const c = p.g.localToWorld(new THREE.Vector3((px - p.m.w / 2) * U, (p.m.h / 2 - py) * U, 0)), z = VH * Math.min(1, W / H * .75) / (across * U * p.s);
  enter(p, W / 2, H / 2, 1.2); to.x = c.x; to.y = c.y; to.z = clamp(z, 1.2, 70);
}
function zoomAt(cx, cy, k) {
  const z = clamp(to.z * k, .9, 70), [wx, wy] = world(cx, cy, to), h = VH / z; to.z = z; to.x = wx - (cx / W - .5) * h * W / H; to.y = wy - (.5 - cy / H) * h;
  if (z < 1.04) leave(); else keepIn();
}
function keepIn() { const p = zoomed; if (!p) return; const hw = p.dw * U * p.s / 2, hh = p.dh * U * p.s / 2; to.x = clamp(to.x, p.x - hw, p.x + hw); to.y = clamp(to.y, p.y - hh, p.y + hh); }
function leave() { if (!zoomed) return; to.z = 1; to.x = 0; to.y = camHome(); leaving = true; body.classList.remove('zoomed'); $('#tip').hidden = true; }
let leaving = false;
function pageAt(cx, cy) { const [x, y] = world(cx, cy); return pages.find(p => p.state === 'ready' && Math.abs(x - p.x) < p.dw * U * p.s / 2 && Math.abs(y - p.y) < p.dh * U * p.s / 2); }
canvas.addEventListener('wheel', e => {
  if (!zoomed && !e.ctrlKey) return;
  e.preventDefault(); const k = Math.exp(-clamp(e.deltaY * (e.deltaMode ? 30 : 1), -160, 160) * (e.ctrlKey ? .006 : .0026));
  if (zoomed && !leaving) zoomAt(e.clientX, e.clientY, k); else if (!zoomed && k > 1) { const p = pageAt(e.clientX, e.clientY); if (p) enter(p, e.clientX, e.clientY, k); }
}, { passive: false });
const ptr = new Map(); let moved = 0, pinch = 0;
canvas.addEventListener('pointerdown', e => { ptr.set(e.pointerId, [e.clientX, e.clientY]); moved = ptr.size > 1 ? 99 : 0; pinch = 0; if (zoomed) canvas.setPointerCapture(e.pointerId); });
addEventListener('pointermove', e => {
  lightTo.set((e.clientX / W - .5) * 1.5, (.5 - e.clientY / H) * 1.3 + .25, .72);
  const q = ptr.get(e.pointerId); if (!q) { if (e.target === canvas) tip(e.clientX, e.clientY); return; }
  const dx = e.clientX - q[0], dy = e.clientY - q[1]; moved += Math.abs(dx) + Math.abs(dy); ptr.set(e.pointerId, [e.clientX, e.clientY]);
  if (ptr.size === 2) {
    const [a, b] = [...ptr.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]), mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    if (pinch) { if (!zoomed) { const p = pageAt(mx, my); if (p && d > pinch) enter(p, mx, my, d / pinch); } else zoomAt(mx, my, d / pinch); } pinch = d;
  }
  if (zoomed && !leaving) { const h = VH / to.z / H / ptr.size; to.x -= dx * h; to.y += dy * h; keepIn(); }
});
const up = e => { ptr.delete(e.pointerId); pinch = 0; }; addEventListener('pointerup', up); addEventListener('pointercancel', up);
canvas.addEventListener('click', e => { if (moved > 6) return; if (!zoomed) { const p = pageAt(e.clientX, e.clientY); if (p) enter(p, e.clientX, e.clientY, 5); } else if (!leaving) zoomAt(e.clientX, e.clientY, e.shiftKey ? .45 : 2.2); });
addEventListener('keydown', e => {
  if (e.target.matches?.('input')) return;
  if (e.key === 'Escape') { closeIndex(); leave(); }
  if (zoomed) { const h = VH / to.z * .12, k = { ArrowLeft: [-h, 0], ArrowRight: [h, 0], ArrowUp: [0, h], ArrowDown: [0, -h] }[e.key]; if (k) { e.preventDefault(); to.x += k[0]; to.y += k[1]; keepIn(); } if (e.key === '+' || e.key === '=') zoomAt(W / 2, H / 2, 1.5); if (e.key === '-') zoomAt(W / 2, H / 2, 1 / 1.5); return; }
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); go(clamp(cur + (e.key === 'ArrowRight' ? 1 : -1), 0, pages.length - 1)); }
  if (e.key === '+' || e.key === '=') enter(pages[cur], W * (wide ? .64 : .5), H * .45, 4);
});
const go = i => scrollTo({ top: i * PITCH * H, behavior: calm ? 'auto' : 'smooth' });
$('#out').onclick = leave; $('#in').onclick = () => zoomAt(W / 2, H / 2, 1.8); $('#less').onclick = () => zoomAt(W / 2, H / 2, 1 / 1.8);
let tipT = 0; const NAME = Object.fromEntries(Object.values(STITCHES).map(s => [s.code, s]));
function tip(cx, cy) {
  const el = $('#tip'); if (!zoomed || leaving || performance.now() - tipT < 40) return; tipT = performance.now(); const p = zoomed; if (!p.rec) return;
  const [x, y] = p.toPage(...world(cx, cy)), h = p.hit(x, y, 7), s = h && NAME[h.kind]; el.hidden = !s; if (!s) return;
  el.innerHTML = `<b style="--c:${p.m.threads[h.col]}"></b><span>${s.name}<i>${s.how}</i></span>`; el.style.transform = `translate(${Math.min(cx + 18, W - 300)}px,${Math.min(cy + 18, H - 90)}px)`;
}

// ---------------------------------------------------------------------------------------------- index of all the pages
const dlg = $('#index'); dlg.innerHTML = `<h2>All the pages</h2><div>${pages.map(p => `<button data-i="${p.i}" class="${p.rot ? 'rot' : ''}"><span><img loading="lazy" src="img/${p.def.id}_thumb.webp" alt=""></span>${p.def.title}</button>`).join('')}</div>`;
const closeIndex = () => { dlg.hidden = true; $('#menu').setAttribute('aria-expanded', false); };
$('#menu').onclick = () => { leave(); dlg.hidden = !dlg.hidden; $('#menu').setAttribute('aria-expanded', !dlg.hidden); };
dlg.addEventListener('click', e => { const b = e.target.closest('[data-i]'); if (b) { closeIndex(); scrollTo({ top: b.dataset.i * PITCH * H, behavior: 'auto' }); } });

// ---------------------------------------------------------------------------------------------- every frame
function wall(p) { const c = new THREE.Color(p.m.cloth), o = {}; c.getHSL(o, THREE.SRGBColorSpace); const dark = o.l < .42 && !p.def.wall; body.style.setProperty('--cloth', p.def.wall || p.m.cloth); body.classList.toggle('red', !!p.def.wall); body.classList.toggle('day', dark); }
let last = performance.now(), shown = -1;
function frame(now) {
  requestAnimationFrame(frame); const gap = now - last, dt = Math.min(.05, gap / 1000); last = now;
  if (gap < 120 && document.hasFocus()) { slow = mix(slow, gap > 28 ? 1 : 0, .02); if (slow > .6 && ratio > 1.25) { ratio -= .25; slow = 0; resize(); } }   // a slower machine gets fewer pixels, not fewer stitches
  time += dt * (calm ? 0 : 1);
  const sc = scrollY; vel = mix(vel, Math.abs(sc - lastScroll) / H / Math.max(dt, .001), .08); lastScroll = sc;
  const e = 1 - Math.exp(-dt * 7); view.z *= Math.pow(to.z / view.z, e); view.x = mix(view.x, to.x, e); view.y = mix(view.y, to.y, e);
  if (leaving) { to.y = camHome(); if (view.z < 1.004) { leaving = false; zoomed = null; view.z = 1; view.x = 0; } }
  camera.position.set(zoomed ? view.x : 0, zoomed ? view.y : camHome(), D / (zoomed ? view.z : 1)); camera.near = camera.position.z * .2; camera.far = camera.position.z * 3 + 5; camera.updateProjectionMatrix();
  light.lerp(lightTo, 1 - Math.exp(-dt * 3));
  const f = sc / H / PITCH; cur = clamp(Math.round(f), 0, pages.length - 1); if (shown !== cur) { shown = cur; wall(pages[cur]); history.replaceState(null, '', '#' + pages[cur].def.id); $('#where').textContent = pages[cur].def.short || pages[cur].def.title; }
  const z = zoomed ? view.z : 1, still = 1 - clamp((z - 1.15) / 1.6);
  for (const p of pages) {
    const d = Math.abs(p.i - f);
    if (d < 1.6 && p.state === 'idle') p.load().catch(err => { console.error(p.def.id, err); p.state = 'idle'; }); if (d > 3.2 && p.state !== 'idle') p.free();
    const vis = p.state === 'ready' && d < 1.05 && !(zoomed && zoomed !== p && z > 1.6); p.g.visible = p.top.visible = vis; if (!vis) { if (d >= 1.05 && !p.hold) { p.prog = 0; p.want = 0; } continue; }
    if (!p.hold) { p.want = d < .5 ? 1 : 0; const r = dt / (p.def.secs || 7); p.prog += clamp(p.want - p.prog, -r * 2.5, r); if (p.range) p.range.value = p.prog * 1000; }
    const th = p.mode === 'thread', u = p.u; p.photo = mix(p.photo, th || u.uPhoto.value === blank ? 0 : 1, 1 - Math.exp(-dt * 6)); p.hi = mix(p.hi, p.hiTo || 0, 1 - Math.exp(-dt * 9));
    u.uTime.value = time; u.uWave.value = (calm ? .25 : .8 + Math.min(vel, 3) * .55) * still * (p.def.taut ? .25 : 1); u.uPx.value = VH / z / H / (p.s * U) / renderer.getPixelRatio(); u.uPhotoOn.value = p.photo; u.uHi.value = p.hi * .93;
    // the pattern is traced on first, then worked over
    p.inkU.uProg.value = clamp(p.prog * 4.2); u.uProg.value = clamp((p.prog - .16) / .84); u.uInkOn.value = (1 - clamp((p.prog - .72) / .28) * .75) * (1 - p.photo) * (p.def.inkOff ? 0 : 1);
    p.thrU.uFade.value = 1 - p.photo; p.ink.visible = u.uInkOn.value > .01; p.thr.visible = p.photo < .99;
  }
  if (zoomed) $('#mag').textContent = '×' + (z < 10 ? z.toFixed(1) : Math.round(z));
  renderer.render(scene, camera);
}
addEventListener('resize', resize); resize();
const start = pages.findIndex(p => '#' + p.def.id === location.hash); if (start > 0) scrollTo(0, start * PITCH * H);
window.__book = { renderer, scene, camera, pages, view, to, enter, leave, go, zoomAt, resize };
requestAnimationFrame(frame); body.classList.add('ready');
