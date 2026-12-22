// Weekly water-health history 2018-2025 for the app's 55 health sites, with the colleague's engine
// (amph_engine.js = health-monitoring branch health/engine.js, unchanged): same daily series, climatology and weekly
// summary as his dashboard, but stitched from the multi-year (reanalysis) datasets so every week has all four factors.
//
//   light     satellite KD490 (OLCI 300 m, multi-year, 2016-) -> lsat; model light at depth only exists from Nov 2024 (lmod)
//   plankton  satellite CHL vs the same ISO week's 2017-2024 median (chlA)
//   temp      model temperature at the meadow depth: multi-year to 2025-07-31, then analysis-forecast (tz)
//   heatwave  SST L4 above the day-of-year 90th percentile 2008-2024 for >= 5 days (hw)
//   oxygen    model O2 at depth (minimum of the week): multi-year to 2024-12-31, then analysis-forecast (o2)
//
// Usage:  node scripts/health_history/build_history.mjs [--from 2018-01-01] [--to 2025-12-31] [--sites id,id|x_*] [--merge]
//         --merge keeps the sites already in history.js and adds / replaces the ones built now
// Output: scripts/viewer/health/history.js   window.HEALTH_HISTORY = {weeks, fields, sites: {id: [[...per week], ...]}}
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
globalThis.window = globalThis;
new Function(fs.readFileSync(path.join(HERE, 'amph_engine.js'), 'utf8'))();
new Function(fs.readFileSync(path.join(HERE, '..', 'viewer', 'health', 'sites.js'), 'utf8'))();
const EXTRA = path.join(HERE, '..', 'viewer', 'health', 'sites_extra.js');      // scripts/health_history/extra_sites.py
if (fs.existsSync(EXTRA)) new Function(fs.readFileSync(EXTRA, 'utf8'))();
const A = window.AMPH;
Object.assign(A.SOURCES, {
  tempMY: ['BLKSEA_MULTIYEAR_PHY_007_004', 'cmems_mod_blk_phy-temp_my_2.5km_P1D-m', 'thetao'],
  o2MY:   ['BLKSEA_MULTIYEAR_BGC_007_005', 'cmems_mod_blk_bgc-bio_my_2.5km_P1D-m', 'o2'],
});
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
const D0 = arg('from', '2018-01-01'), D1 = arg('to', '2025-12-31');
const only = arg('sites', null);
const SITES = window.HEALTH_SITES.filter(s => !only || only.split(',').some(p => p.endsWith('*') ? s.id.startsWith(p.slice(0, -1)) : s.id === p));
const FIELDS = ['lsat', 'lmod', 'tz', 'hw', 'chlA', 'o2', 'nKd'];
const ROUND = {lsat: 1, lmod: 1, tz: 1, hw: 0, chlA: 2, o2: 1, nKd: 0};

// model series at the meadow depth: multi-year store up to its last day, then the analysis-forecast store
async function stitched(myKey, nrtKey, site, z) {
  const my = await A.open(myKey), nrt = await A.open(nrtKey);
  let r = 1, a = await A.series(my, site.lat, site.lon, r, D0, D1, A.elevIndex(my, z));
  if (!Object.keys(a).length) { r = 2; a = await A.series(my, site.lat, site.lon, r, D0, D1, A.elevIndex(my, z)); }
  const last = my.dates[my.dates.length - 1];
  const b = await A.series(nrt, site.lat, site.lon, r, last > D0 ? last : D0, D1, A.elevIndex(nrt, z));
  for (const d in b) if (d > last) a[d] = b[d];
  return {s: a, r};
}

async function siteWeeks(site) {
  const z = Math.max(1, site.depth), out = {};
  const put = (name, obj, f) => { for (const d in obj) (out[d] = out[d] || {})[name] = f ? f(obj[d]) : obj[d]; };
  put('kd', await A.series(await A.open('kd'), site.lat, site.lon, 1, D0, D1));
  put('chl', await A.series(await A.open('chl'), site.lat, site.lon, 1, D0, D1));
  put('sst', await A.series(await A.open('sst'), site.lat, site.lon, 1, D0, D1), v => v - 273.15);
  const t = await stitched('tempMY', 'temp', site, z); put('tz', t.s);
  put('o2', (await stitched('o2MY', 'o2', site, z)).s);
  const L = await A.open('light');                                    // model light only from Nov 2024
  const lz = await A.series(L, site.lat, site.lon, t.r, D0, D1, A.elevIndex(L, z)), l0 = await A.series(L, site.lat, site.lon, t.r, D0, D1, L.elev.length - 1);
  const lp = {}; for (const d in lz) if (l0[d] > 0) lp[d] = 100 * lz[d] / l0[d]; put('lmod', lp);
  const clim = await A.siteClim(site, '2017-01-01', '2024-12-31');
  return A.weekly(site, out, clim);
}

const weeksAll = [];
for (let d = new Date(D0 + 'T00:00:00Z'); d.toISOString().slice(0, 10) <= D1; d.setUTCDate(d.getUTCDate() + 1))
  if (d.getUTCDay() === 1) weeksAll.push(d.toISOString().slice(0, 10));
const res = {weeks: weeksAll, fields: FIELDS, from: D0, to: D1, generated: new Date().toISOString().slice(0, 10), sites: {}};
const PAR = 4;
let next = 0, done = 0;
async function worker() {
  while (next < SITES.length) {
    const s = SITES[next++], t0 = Date.now();
    for (let attempt = 1; ; attempt++) {
      try {
        const wk = await siteWeeks(s), byW = Object.fromEntries(wk.map(x => [x.w, x]));
        res.sites[s.id] = weeksAll.map(w => { const x = byW[w];
          return FIELDS.map(f => x && x[f] != null && isFinite(x[f]) ? +x[f].toFixed(ROUND[f]) : null); });
        break;
      } catch (e) {
        if (attempt >= 3) { console.log(`${s.id}: FAILED ${e.message}`); break; }
        await new Promise(r => setTimeout(r, 5000 * attempt));
      }
    }
    // each site has its own small window: drop the chunk caches so memory stays flat
    for (const k in A.stores) A.stores[k].cache = {};
    console.log(`${++done}/${SITES.length} ${s.id} ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  }
}
await Promise.all(Array.from({length: PAR}, worker));
const outFile = path.join(HERE, '..', 'viewer', 'health', 'history.js');
if (process.argv.includes('--merge') && fs.existsSync(outFile)) {
  const s = fs.readFileSync(outFile, 'utf8'), old = JSON.parse(s.slice(s.indexOf('{'), s.lastIndexOf('}') + 1));
  if (old.weeks.join() !== res.weeks.join()) throw new Error('--merge needs the same --from/--to as the existing history');
  res.sites = {...old.sites, ...res.sites};
}
fs.writeFileSync(outFile, '// built by scripts/health_history/build_history.mjs (Copernicus Marine, weekly, all four health factors)\n'
  + 'window.HEALTH_HISTORY = ' + JSON.stringify(res) + ';\n');
console.log(`${Object.keys(res.sites).length} sites x ${weeksAll.length} weeks -> ${outFile} (${(fs.statSync(outFile).size / 1e6).toFixed(1)} MB)`);
