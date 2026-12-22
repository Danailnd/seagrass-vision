/* Seagrass health engine, ported unchanged in its logic from the health-monitoring branch (health/dashboard.html by
   Alexander Nikolov; thresholds and sources: docs/health-metrics.md on that branch). Only the parts the combined app
   uses: snapshot decoding, the weekly health check, labels, pressure, season (restoration) score, actions, trends.
   Left out: sensors, weather, AI check, live updates. Needs health/data/{sites,health_snapshot,pressures,trends}.js.
   Exposes window.HEALTH. */
(function () {
'use strict';
const SN = window.HEALTH_SNAPSHOT || {fields: [], weeks2025: [], weeksNow: [], sites: [], data: ''};
const ALPHA = []; for (let c = 40; c <= 126; c++) if (c !== 92) ALPHA.push(String.fromCharCode(c));
const IDX = {}; ALPHA.forEach((ch, i) => IDX[ch] = i);
const SCALE = {lsat: 1, lmod: 1, tz: 0.5, hw: 1, chlA: 0.1, o2: 5, nKd: 1};
const F = SN.fields;
const SITES = (window.HEALTH_SITES || []).map(s => ({...s}));
const DATA = {};
const WEEKS = {r: SN.weeks2025.slice(), n: SN.weeksNow.slice()};
(function decode() {
  const recs = SN.data.split('|'), nr = SN.weeks2025.length, nW = nr + SN.weeksNow.length;
  SN.sites.forEach((id, si) => { const r = recs[si] || '', ws = [];
    for (let w = 0; w < nW; w++) { const o = {}; F.forEach((f, j) => { const ch = r[w * F.length + j]; o[f] = (ch === undefined || ch === '!') ? null : IDX[ch] * SCALE[f]; });
      if (o.nKd == null) o.nKd = 0; if (o.hw == null) o.hw = 0; ws.push(o); }
    DATA[id] = {r: ws.slice(0, nr), n: ws.slice(nr)}; });
})();

/* ---------- scoring (docs/health-metrics.md) ---------- */
const W = {light: .40, temp: .25, o2: .20, chl: .15};
const species = s => s.depth <= 3 ? 'Zostera noltei' : 'Zostera marina';
const tLimits = s => s.depth <= 3 ? [30, 35] : [25, 28.6];

function evalWeek(site, w0) {
  if (!w0) return null;
  const w = {...w0};
  const T = tLimits(site), ind = {};
  const L = w.lsat != null ? w.lsat : w.lmod, src = w.lsat != null ? 'satellite' : (w.lmod != null ? 'model' : null);
  if (L != null) ind.light = {v: L, src, lvl: L >= 20 ? 'g' : L >= 11 ? 'a' : 'r', s: L >= 20 ? 100 : L >= 11 ? 40 + 30 * (L - 11) / 9 : Math.max(0, 40 * (L - 3) / 8)};
  if (w.tz != null) { let s = w.tz <= T[0] ? 100 : w.tz <= T[1] ? 70 - 30 * (w.tz - T[0]) / (T[1] - T[0]) : Math.max(0, 40 - 40 * (w.tz - T[1]) / 3);
    s = Math.max(0, s - Math.min(30, (w.hw || 0) * 5));
    ind.temp = {v: w.tz, s, hw: w.hw || 0, lvl: w.tz > T[1] ? 'r' : (w.tz > T[0] || w.hw > 0) ? 'a' : 'g'}; }
  if (w.o2 != null) { const v = w.o2; ind.o2 = {v, s: v >= 125 ? 100 : v >= 62.5 ? 40 + 30 * (v - 62.5) / 62.5 : 40 * v / 62.5, lvl: v >= 125 ? 'g' : v >= 62.5 ? 'a' : 'r'}; }
  if (w.chlA != null) { const a = w.chlA; ind.chl = {v: a, s: a <= 1.3 ? 100 : a <= 2 ? 70 - 30 * (a - 1.3) / 0.7 : Math.max(0, 40 - 40 * (a - 2)), lvl: a <= 1.3 ? 'g' : a <= 2 ? 'a' : 'r'}; }
  const keys = Object.keys(ind); let sw = 0, ss = 0; for (const k of keys) { sw += W[k]; ss += W[k] * ind[k].s; }
  let conf = (w.nKd >= 2 && keys.length === 4) ? 'high' : (keys.length >= 3 && L != null) ? 'medium' : 'low';
  const disagree = w.lsat != null && w.lmod != null && Math.abs(w.lsat - w.lmod) > 15;
  if (disagree && conf === 'high') conf = 'medium';
  const hi = keys.length ? ss / sw : null;
  const st = (conf === 'low' || hi == null) ? 'n' : hi >= 75 ? 'g' : hi >= 50 ? 'a' : 'r';
  return {ind, hi, conf, st, labels: labels(site, ind)};
}
function labels(site, ind) {
  const out = [], sp = species(site), T = tLimits(site);
  if (ind.light) { const v = Math.round(ind.light.v);
    if (ind.light.lvl === 'g') out.push(['p', `Clean water: ${v}% of sunlight reaches the seabed`]);
    else if (ind.light.lvl === 'a') out.push(['w', `Water getting murky: ${v}% of sunlight reaches the seabed`]);
    else out.push(['m', `Murky water: only ${v}% of sunlight reaches the seabed`]); }
  if (ind.temp) { const t = ind.temp.v.toFixed(1);
    if (ind.temp.lvl === 'r') out.push(['m', `Heat stress: ${t} °C, above the ${T[1]} °C limit for ${sp}`]);
    else if (ind.temp.v > T[0]) out.push(['w', `Warm water: ${t} °C`]);
    else out.push(['p', `Temperature OK: ${t} °C`]);
    if (ind.temp.hw > 0) out.push(['m', `Marine heatwave: ${ind.temp.hw} day(s)`]); }
  if (ind.o2) { const mg = (ind.o2.v * 0.032).toFixed(1);
    if (ind.o2.lvl === 'g') out.push(['p', `Enough oxygen: ${mg} mg/L`]);
    else if (ind.o2.lvl === 'a') out.push(['w', `Low oxygen: ${mg} mg/L`]);
    else out.push(['m', `Oxygen depletion: ${mg} mg/L`]); }
  if (ind.chl) { const a = ind.chl.v.toFixed(1);
    if (ind.chl.lvl === 'r') out.push(['m', `Algal bloom: ${a}× the normal plankton`]);
    else if (ind.chl.lvl === 'a') out.push(['w', `More plankton than usual: ${a}×`]);
    else out.push(['p', `Normal plankton: ${a}×`]); }
  return out;
}

/* weekly history 2018-2025 for every site (scripts/health_history/build_history.mjs -> health/history.js): the same
   weekly fields, from the multi-year Copernicus Marine datasets; used for the months the snapshot does not cover */
const HI = window.HEALTH_HISTORY, HWK = {};
if (HI) HI.weeks.forEach((w, i) => (HWK[w.slice(0, 7)] = HWK[w.slice(0, 7)] || []).push(i));
const histWeek = (id, i) => { const r = HI && HI.sites[id] && HI.sites[id][i]; if (!r) return null;
  const o = {}; HI.fields.forEach((f, j) => o[f] = r[j]); if (o.nKd == null) o.nKd = 0; if (o.hw == null) o.hw = 0; return o; };

/* one month of our app -> the weeks of the health data in that month; the latest week with a usable check wins.
   The snapshot (Apr-Sep 2025, latest weeks of 2026) first, else the history. */
function evalMonth(site, month) {
  const d = DATA[site.id];
  let best = null;
  const take = (e, wk) => { if (e && (!best || e.st !== 'n' || best.e.st === 'n')) best = {e, week: wk}; };
  if (d) for (const m of ['r', 'n']) WEEKS[m].forEach((wk, i) => { if (wk.slice(0, 7) === month) take(evalWeek(site, d[m][i]), wk); });
  if ((!best || best.e.st === 'n') && HWK[month]) HWK[month].forEach(i => take(evalWeek(site, histWeek(site.id, i)), HI.weeks[i]));
  return best;
}
const hasMonth = month => WEEKS.r.concat(WEEKS.n).some(w => w.slice(0, 7) === month) || !!HWK[month];

/* ---------- human pressure and seabed (EMODnet) ---------- */
const PR = (window.HEALTH_PRESSURES || {sites: {}}).sites;
const lvl = (v, a, b) => v == null ? null : v < a ? 'low' : v < b ? 'medium' : 'high';
function pressure(site) {
  const p = PR[site.id]; if (!p) return null;
  return {fishing: {v: p.fishing, l: lvl(p.fishing, 0.5, 3)}, leisure: {v: p.leisure, l: lvl(p.leisure, 1, 10)}, ships: {v: p.allShips, l: lvl(p.allShips, 10, 100)}, substrate: p.substrate};
}
function penalties(site, substrate) {           // substrate: override (e.g. a restoration patch's own seabed)
  const p = pressure(site), out = []; if (!p) return {total: 0, list: []};
  const pen = {low: 0, medium: 4, high: 10};
  if (pen[p.fishing.l]) out.push({v: pen[p.fishing.l], t: `${p.fishing.l === 'high' ? 'Heavy' : 'Some'} fishing-boat traffic`});
  if (pen[p.leisure.l]) out.push({v: pen[p.leisure.l], t: `${p.leisure.l === 'high' ? 'Many' : 'Some'} leisure boats (anchoring)`});
  if (p.ships.l === 'high') out.push({v: 10, t: 'Close to a port or shipping lane'}); else if (p.ships.l === 'medium') out.push({v: 3, t: 'Moderate ship traffic'});
  const sub = substrate !== undefined ? substrate : (site.kind !== 'meadow' ? p.substrate : null);
  if (sub && /Rock/.test(sub)) out.push({v: 20, t: 'Rocky seabed: Zostera needs sand or mud'});
  else if (sub && /Coarse/.test(sub)) out.push({v: 5, t: 'Coarse seabed: less ideal for rooting'});
  return {total: out.reduce((a, x) => a + x.v, 0), list: out};
}

/* ---------- 2025 growing season: share of weeks each condition was green (the restoration water score) ---------- */
const SEASON = {};
function water(site) {
  if (site.id in SEASON) return SEASON[site.id];
  const d = DATA[site.id]; if (!d) return SEASON[site.id] = null;
  const ev = d.r.map(w => evalWeek(site, w)).filter(e => e && e.conf !== 'low');
  if (ev.length < 6) return SEASON[site.id] = {n: ev.length, water: null};
  const frac = k => { const a = ev.filter(e => e.ind[k]); return a.length ? a.filter(e => e.ind[k].lvl === 'g').length / a.length : null; };
  const f = {light: frac('light'), temp: frac('temp'), o2: frac('o2'), chl: frac('chl')};
  let sw = 0, ss = 0; for (const k in f) if (f[k] != null) { sw += W[k]; ss += W[k] * f[k]; }
  return SEASON[site.id] = {n: ev.length, water: sw ? 100 * ss / sw : null, ...f};
}
function suitability(site, substrate) {        // water score - pressure points; same cut-offs as his ranking
  const w = water(site); if (!w || w.water == null) return null;
  const pe = penalties(site, substrate), score = Math.max(0, w.water - pe.total);
  return {score, water: w.water, pen: pe, verdict: score >= 85 ? 'Good for replanting' : score >= 70 ? 'Possible, check on site first' : 'Not recommended',
          lvl: score >= 85 ? 'g' : score >= 70 ? 'a' : 'r'};
}

function actions(s, e) {
  const out = [], p = pressure(s), I = e ? e.ind : {};
  if (I.o2 && I.o2.lvl === 'r') out.push('Urgent: diver or drop-camera check. Low oxygen can kill a meadow within days.');
  if (I.light && I.light.lvl !== 'g' && I.chl && I.chl.lvl !== 'g') out.push('Murky water with extra plankton: check wastewater outflows and river plumes nearby.');
  else if (I.light && I.light.lvl === 'r') out.push('Murky water without a bloom: check for dredging, construction or storm runoff nearby.');
  if (I.temp && (I.temp.lvl === 'r' || I.temp.hw > 0)) out.push('Heat stress: avoid extra stress here (anchoring, dredging) until the water cools.');
  if (p && p.leisure.l === 'high') out.push('Many leisure boats: propose eco-moorings or a no-anchoring zone.');
  if (p && p.fishing.l === 'high') out.push('Heavy fishing traffic: ask the fisheries agency (IARA) for patrols.');
  if (s.kind !== 'meadow') out.push('Not dive-verified yet: confirm with a dive or drop camera.');
  if (!out.length) out.push('Conditions are fine. Keep monitoring.');
  return out;
}

/* ---------- year-by-year water clarity (trends.js) ---------- */
const TR = window.HEALTH_TRENDS, TRD = {};
(function decodeTrends() { if (!TR) return; const rec = TR.data.split('|'), v = ch => ch === '!' || ch === undefined ? null : IDX[ch];
  TR.sites.forEach((id, i) => { const r = rec[i] || ''; TRD[id] = TR.years.map((y, k) => ({y, ls: v(r[k * 3]), la: v(r[k * 3 + 1]), cs: v(r[k * 3 + 2]) == null ? null : v(r[k * 3 + 2]) / 10})); }); })();
const clarity = (id, year) => { const t = TRD[id]; const x = t && t.find(r => r.y === year); return x ? x.ls : null; };
const clarityNormal = id => { const t = TRD[id]; if (!t) return null; const a = t.filter(x => x.y <= 2024 && x.ls != null).map(x => x.ls).sort((x, y) => x - y);
  return a.length ? (a.length % 2 ? a[a.length >> 1] : (a[a.length / 2 - 1] + a[a.length / 2]) / 2) : null; };

/* nearest monitored site (km) */
function nearest(lat, lon, maxKm = 4) {
  let best = null;
  for (const s of SITES) {
    const dy = (s.lat - lat) * 111.2, dx = (s.lon - lon) * 111.2 * Math.cos(lat * Math.PI / 180), d = Math.hypot(dx, dy);
    if (d <= maxKm && (!best || d < best.km)) best = {site: s, km: d};
  }
  return best;
}

// light sub-score of evalWeek for a light value (% of sunlight at the seabed), for years without weekly checks
const lightScore = L => L >= 20 ? 100 : L >= 11 ? 40 + 30 * (L - 11) / 9 : Math.max(0, 40 * (L - 3) / 8);
window.HEALTH = {SITES, evalMonth, hasMonth, pressure, penalties, water, suitability, actions, clarity, clarityNormal, nearest, species, W, lightScore};
})();
