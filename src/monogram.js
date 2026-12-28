// Initials in Ajji's flowered alphabet, inside one of her wreaths. Letters and wreath are real stitches from her pages, put together here.
const files = {}, get = id => files[id] ||= fetch(`data/${id}.bin`).then(r => { if (!r.ok) { delete files[id]; throw Error(r.status); } return r.arrayBuffer(); }).then(b => new Uint16Array(b));

// a thread too close to the cloth would vanish, so it is swapped for a paler or a deeper one
const rgb = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16));
function stand(c, cloth) {
  const a = rgb(c), b = rgb(cloth), d = Math.hypot((a[0] - b[0]) * .55, (a[1] - b[1]) * .77, (a[2] - b[2]) * .35), light = b[0] * .3 + b[1] * .59 + b[2] * .11 > 120, t = Math.max(0, 1 - d / 66), m = (a[0] + a[1] + a[2]) / 3;
  const to = a.map(v => Math.min(255, Math.max(0, light ? m * .74 + (v - m) * 2.5 : 255 - (255 - m) * .5 + (v - m) * 1.3)));
  return '#' + a.map((v, i) => Math.round(v + (to[i] - v) * t).toString(16).padStart(2, '0')).join('');
}

export async function monogram(want, index) {
  const A = index.alphabet, F = index.wreaths, wr = F.frames[want.wreath] || Object.values(F.frames)[0], letters = [...want.letters].slice(0, 3).map(c => c.charCodeAt(0) - 65);
  const [ra, rf] = await Promise.all([get('alphabet'), get('wreaths')]), n0 = A.threads.length, parts = [], groups = [], place = [], kinds = {}; let count = 0;
  const NAMES = ['satin', 'longshort', 'fishbone', 'stem', 'back', 'straight', 'chain', 'daisy', 'knot', '', 'weave', 'cross'], span = Math.max(A.w, A.h, F.w, F.h);
  const take = (r, m, g, colour, x, y, k) => {                     // copy one motif's stitches, renumbered
    const s = Math.max(m.w, m.h) / span, out = []; for (let i = m.ink * 8; i < r.length; i += 8) if (r[i + 7] === g) { out.push(r[i] * s, r[i + 1] * s, r[i + 2] * s, r[i + 3] * s, r[i + 4], r[i + 5] + colour, r[i + 6], groups.length); const nm = NAMES[r[i + 5] >> 8]; kinds[nm] = (kinds[nm] || 0) + 1; count++; }
    parts.push(out); groups.push(m.groups[g]); place.push([x, y, 0, k]);
  };
  const g = F.groups[wr.group]; take(rf, F, wr.group, n0, 0, 0, 1);
  // letters side by side, as large as the wreath's opening allows
  const gap = 30, box = letters.map(l => A.groups[l]), w = box.reduce((s, b) => s + b[2], 0) + gap * (box.length - 1), h = Math.max(...box.map(b => b[3])), [bx, by, bw, bh] = wr.box[letters.length - 1], k = Math.min(1.5, bw / w, bh / h); let x = bx - g[0] - w * k / 2;
  letters.forEach((l, i) => { take(ra, A, l, 0, x + box[i][2] * k / 2, by - g[1], k); x += (box[i][2] + gap) * k; });
  const W = g[2] + 90, H = g[3] + 90; place.forEach(p => { p[0] += W / 2; p[1] += H / 2; });
  const buf = new Uint16Array(count * 8); let o = 0; for (const p of parts) { buf.set(p, o); o += p.length; }
  // the wreath first, then one letter after another
  const N = parts.length; o = 0; parts.forEach((p, j) => { const [a, b] = j === 0 ? [0, .55] : [.45 + .5 * (j - 1) / (N - 1), .45 + .5 * j / (N - 1) + .05]; for (let i = 4; i < p.length; i += 8) buf[o + i] = Math.min(65535, (a + (b - a) * p[i] / 65535) * 65535); o += p.length; });
  return { buf: buf.buffer, m: { w: span, h: span, sp: A.sp, ink: 0, stitches: count, cloth: want.cloth, threads: [...A.threads, ...F.threads].map(c => stand(c, want.cloth)), kinds, groups, layouts: [{ w: W, h: H, at: place }] } };
}

const CLOTHS = [['#6d1f2c', 'Wine'], ['#123f47', 'Peacock'], ['#efe3cf', 'Ivory'], ['#e7b9bf', 'Rose'], ['#2a2f58', 'Indigo'], ['#d9a62c', 'Turmeric']];
export function monogramForm(p) {
  const w = p.want_ || p.def.compose;
  return `<form class="mono" onsubmit="return false"><label>Up to three initials<input name="letters" maxlength="3" autocomplete="off" autocapitalize="characters" spellcheck="false" value="${w.letters}"></label>
    <div class="picks" role="group" aria-label="Wreath">${Object.entries(p.def.wreaths).map(([id, name]) => `<button type="button" data-set="wreath:${id}" aria-pressed="${w.wreath === id}">${name}</button>`).join('')}</div>
    <div class="cloths" role="group" aria-label="Cloth">${CLOTHS.map(([c, name]) => `<button type="button" data-set="cloth:${c}" style="--c:${c}" title="${name}" aria-label="${name}" aria-pressed="${w.cloth === c}"></button>`).join('')}</div></form>`;
}
