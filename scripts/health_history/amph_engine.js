/* Amphitrite health engine: reads Copernicus Marine (public ARCO Zarr stores) directly in the browser.
   No account, no server. Decodes Blosc+LZ4 chunks with the small decoder below. */
(function(){
const A = window.AMPH = window.AMPH || {};
A.STAC = 'https://stac.marine.copernicus.eu/metadata';
// [product, dataset prefix (latest version is picked), variable]
A.SOURCES = {
  kd:   ['OCEANCOLOUR_BLK_BGC_L3_MY_009_153', 'cmems_obs-oc_blk_bgc-transp_my_l3-olci-300m_P1D', 'KD490'],
  chl:  ['OCEANCOLOUR_BLK_BGC_L3_MY_009_153', 'cmems_obs-oc_blk_bgc-plankton_my_l3-olci-300m_P1D', 'CHL'],
  kdN:  ['OCEANCOLOUR_BLK_BGC_L3_NRT_009_151', 'cmems_obs-oc_blk_bgc-transp_nrt_l3-olci-300m_P1D', 'KD490'],
  chlN: ['OCEANCOLOUR_BLK_BGC_L3_NRT_009_151', 'cmems_obs-oc_blk_bgc-plankton_nrt_l3-olci-300m_P1D', 'CHL'],
  sst:  ['SST_BS_SST_L4_NRT_OBSERVATIONS_010_006', 'SST_BS_SST_L4_NRT_OBSERVATIONS_010_006_c_V2', 'analysed_sst'],
  temp: ['BLKSEA_ANALYSISFORECAST_PHY_007_001', 'cmems_mod_blk_phy-temp_anfc_2.5km_P1D-m', 'thetao'],
  light:['BLKSEA_ANALYSISFORECAST_BGC_007_010', 'cmems_mod_blk_bgc-optics_anfc_2.5km_P1D-m', 'lght'],
  o2:   ['BLKSEA_ANALYSISFORECAST_BGC_007_010', 'cmems_mod_blk_bgc-pp-o2_anfc_2.5km_P1D-m', 'o2'],
};

/* ---------- Blosc (LZ4, byte shuffle) decoder ---------- */
function lz4(src, dst, d){ let s=0; while(s<src.length){ const t=src[s++]; let l=t>>4; if(l===15){ let b; do{ b=src[s++]; l+=b; }while(b===255); }
  for(let i=0;i<l;i++) dst[d++]=src[s++]; if(s>=src.length) break; const off=src[s]|(src[s+1]<<8); s+=2; let m=t&15;
  if(m===15){ let b; do{ b=src[s++]; m+=b; }while(b===255); } m+=4; let p=d-off; for(let i=0;i<m;i++) dst[d++]=dst[p++]; } }
A.blosc = function(buf){ const b=new Uint8Array(buf), dv=new DataView(buf);
  const flags=b[2], ts=b[3], nbytes=dv.getUint32(4,true), bsize=dv.getUint32(8,true), out=new Uint8Array(nbytes);
  if(flags&2){ out.set(b.subarray(16,16+nbytes)); return out; }
  if(((flags>>5)&7)!==1) throw new Error('unsupported blosc codec');
  const nblocks=Math.ceil(nbytes/bsize), shuf=flags&1, split=!(flags&0x10), left=nbytes%bsize, tmp=new Uint8Array(bsize);
  for(let k=0;k<nblocks;k++){ const isLeft=left>0&&k===nblocks-1, bl=isLeft?left:bsize, ns=(split&&shuf&&ts>1&&!isLeft)?ts:1, neb=bl/ns;
    let p=dv.getUint32(16+4*k,true), dp=0;
    for(let s=0;s<ns;s++){ const cs=dv.getInt32(p,true); p+=4;
      if(cs<0) tmp.fill((-cs)&255,dp,dp+neb); else if(cs===0) tmp.fill(0,dp,dp+neb); else if(cs===neb){ tmp.set(b.subarray(p,p+neb),dp); p+=cs; } else { lz4(b.subarray(p,p+cs),tmp,dp); p+=cs; }
      dp+=neb; }
    const o=k*bsize; if(shuf&&ts>1){ const n=(bl/ts)|0; for(let i=0;i<n;i++) for(let j=0;j<ts;j++) out[o+i*ts+j]=tmp[j*n+i]; for(let i=n*ts;i<bl;i++) out[o+i]=tmp[i]; } else out.set(tmp.subarray(0,bl),o); }
  return out; };

/* ---------- Zarr store access ---------- */
const TYPED = {'<f4':Float32Array,'<f8':Float64Array,'<i4':Int32Array,'<i2':Int16Array,'<i8':BigInt64Array};
const json = u => fetch(u).then(r=>{ if(!r.ok) throw new Error(r.status+' '+u); return r.json(); });
A.stores = {};
A.open = async function(key){
  if(A.stores[key]) return A.stores[key];
  const [prod, prefix, v] = A.SOURCES[key];
  const p = await json(`${A.STAC}/${prod}/product.stac.json`);
  const ids = (p.links||[]).filter(l=>l.rel==='item').map(l=>l.href.replace('/dataset.stac.json','')).filter(h=>h.startsWith(prefix+'_')).sort();
  if(!ids.length) throw new Error('dataset not found: '+prefix);
  const it = await json(`${A.STAC}/${prod}/${ids[ids.length-1]}/dataset.stac.json`);
  const base = it.assets.geoChunked.href, md = (await json(base+'/.zmetadata')).metadata;
  const arr = async name => { const za=md[name+'/.zarray'], T=TYPED[za.dtype], c=za.chunks[0], out=[];
    for(let i=0;i<Math.ceil(za.shape[0]/c);i++){ const r=await fetch(`${base}/${name}/${i}`); if(!r.ok) continue; const a=new T(A.blosc(await r.arrayBuffer()).buffer); for(const x of a) out.push(Number(x)); }
    return out.slice(0,za.shape[0]); };
  const tu = md['time/.zattrs'].units.match(/(\w+) since (\S+)( (\S+))?/), mult={seconds:1,minutes:60,hours:3600,days:86400}[tu[1]];
  const t0 = Date.parse(tu[2]+'T'+(tu[4]||'00:00:00')+'Z');
  const dates = (await arr('time')).map(x=>new Date(t0+x*mult*1000).toISOString().slice(0,10));
  const S = { key, v, base, md, dates, dsid: ids[ids.length-1], lat: await arr('latitude'), lon: await arr('longitude'),
              elev: md['elevation/.zarray'] ? await arr('elevation') : null, cache: {} };
  return A.stores[key] = S; };
A.chunk = async function(S, idx){ const k=S.v+'/'+idx.join('.'); if(k in S.cache) return S.cache[k];
  const r = await fetch(S.base+'/'+k); let a=null;
  if(r.ok){ const za=S.md[S.v+'/.zarray']; a=new TYPED[za.dtype](A.blosc(await r.arrayBuffer()).buffer); }
  else if(r.status!==403 && r.status!==404) throw new Error('HTTP '+r.status);
  return S.cache[k]=a; };
const nearest = (arr,x) => { let b=0,bd=1e9; for(let i=0;i<arr.length;i++){ const d=Math.abs(arr[i]-x); if(d<bd){bd=d;b=i;} } return b; };
/* daily mean of valid pixels in a (2r+1)^2 window around (lat,lon), dates d0..d1, optional elevation index */
A.series = async function(S, lat, lon, r, d0, d1, ei){
  const za=S.md[S.v+'/.zarray'], at=S.md[S.v+'/.zattrs']||{}, fill=za.fill_value, sc=at.scale_factor||1, off=at.add_offset||0, ch=za.chunks, nd=za.shape.length;
  const yi=nearest(S.lat,lat), xi=nearest(S.lon,lon); let t0=S.dates.findIndex(d=>d>=d0); if(t0<0) return {};
  let t1=S.dates.length-1; while(t1>0&&S.dates[t1]>d1) t1--; if(t1<t0) return {};
  const cy=ch[nd-2], cx=ch[nd-1], ct=ch[0], sum={}, n={};
  for(let tc=Math.floor(t0/ct); tc<=Math.floor(t1/ct); tc++) for(let yc=Math.floor((yi-r)/cy); yc<=Math.floor((yi+r)/cy); yc++) for(let xc=Math.floor((xi-r)/cx); xc<=Math.floor((xi+r)/cx); xc++){
    if(yc<0||xc<0) continue;
    const a = await A.chunk(S, nd===4 ? [tc, Math.floor(ei/ch[1]), yc, xc] : [tc, yc, xc]); if(!a) continue;
    for(let t=Math.max(t0,tc*ct); t<=Math.min(t1,tc*ct+ct-1); t++) for(let y=Math.max(yi-r,yc*cy); y<=Math.min(yi+r,yc*cy+cy-1); y++) for(let x=Math.max(xi-r,xc*cx); x<=Math.min(xi+r,xc*cx+cx-1); x++){
      const o = nd===4 ? (((t-tc*ct)*ch[1]+(ei%ch[1]))*cy+(y-yc*cy))*cx+(x-xc*cx) : ((t-tc*ct)*cy+(y-yc*cy))*cx+(x-xc*cx);
      const v=a[o]; if(v===fill||v!==v||v===undefined||v<=-998) continue; const d=S.dates[t]; sum[d]=(sum[d]||0)+v*sc+off; n[d]=(n[d]||0)+1; } }
  const out={}; for(const d in sum) out[d]=sum[d]/n[d]; return out; };
A.elevIndex = (S, depth) => nearest(S.elev, -Math.max(0.5, depth));

/* ---------- per-site daily data ---------- */
A.siteDaily = async function(site, d0, d1, opts={}){
  const S={}; for(const k of ['kd','chl','sst','temp','light','o2']) S[k]=await A.open(k);
  const z = Math.max(1, site.depth), out = {};
  const put=(name,obj,f)=>{ for(const d in obj){ (out[d]=out[d]||{})[name]=f?f(obj[d]):obj[d]; } };
  put('kd',  await A.series(S.kd,  site.lat, site.lon, 1, d0, d1));
  put('chl', await A.series(S.chl, site.lat, site.lon, 1, d0, d1));
  if(opts.nrt){ for(const [k,src] of [['kd','kdN'],['chl','chlN']]){ try{ const N=await A.open(src); const s=await A.series(N, site.lat, site.lon, 1, d0, d1); for(const d in s) if(!(out[d]&&out[d][k]!=null)) (out[d]=out[d]||{})[k]=s[d]; }catch(e){} } }
  put('sst', await A.series(S.sst, site.lat, site.lon, 1, d0, d1), v=>v-273.15);
  let r=1, tz=await A.series(S.temp, site.lat, site.lon, r, d0, d1, A.elevIndex(S.temp,z)); if(!Object.keys(tz).length){ r=2; tz=await A.series(S.temp, site.lat, site.lon, r, d0, d1, A.elevIndex(S.temp,z)); }
  put('tz', tz);
  const lz=await A.series(S.light, site.lat, site.lon, r, d0, d1, A.elevIndex(S.light,z)), l0=await A.series(S.light, site.lat, site.lon, r, d0, d1, S.light.elev.length-1);
  const lp={}; for(const d in lz) if(l0[d]>0) lp[d]=100*lz[d]/l0[d]; put('lmod', lp);
  put('o2', await A.series(S.o2, site.lat, site.lon, r, d0, d1, A.elevIndex(S.o2,z)));
  return out; };

/* climatology: KD490/CHL weekly medians (ISO week) over baseline years, SST 90th percentile per day-of-year (+-7 d) */
const isoWeek = ds => { const d=new Date(ds+'T00:00:00Z'), day=(d.getUTCDay()+6)%7; d.setUTCDate(d.getUTCDate()-day+3); const y=d.getUTCFullYear(), j=new Date(Date.UTC(y,0,4)); return 1+Math.round(((d-j)/864e5-3+((j.getUTCDay()+6)%7))/7); };
const doy = ds => { const d=new Date(ds+'T00:00:00Z'); return Math.floor((d-Date.UTC(d.getUTCFullYear(),0,1))/864e5); };
const median = a => { if(!a.length) return null; const s=[...a].sort((x,y)=>x-y), m=s.length>>1; return s.length%2?s[m]:(s[m-1]+s[m])/2; };
const pct = (a,p) => { if(!a.length) return null; const s=[...a].sort((x,y)=>x-y); return s[Math.min(s.length-1,Math.floor(p*s.length))]; };
A.isoWeek = isoWeek; A.median = median;
A.siteClim = async function(site, y0='2017-01-01', y1='2024-12-31'){
  const kd=await A.open('kd'), chl=await A.open('chl'), sst=await A.open('sst');
  const k=await A.series(kd, site.lat, site.lon, 1, y0, y1), c=await A.series(chl, site.lat, site.lon, 1, y0, y1), s=await A.series(sst, site.lat, site.lon, 1, '2008-01-01', y1);
  const wk={}, wc={}, ds=[]; for(const d in k){ (wk[isoWeek(d)]=wk[isoWeek(d)]||[]).push(k[d]); } for(const d in c){ (wc[isoWeek(d)]=wc[isoWeek(d)]||[]).push(c[d]); }
  const byDoy={}; for(const d in s){ const j=doy(d); for(let o=-7;o<=7;o++){ const jj=(j+o+366)%366; (byDoy[jj]=byDoy[jj]||[]).push(s[d]-273.15); } }
  const out={kdW:{},chlW:{},sst90:{}}; for(const w in wk) out.kdW[w]=median(wk[w]); for(const w in wc) out.chlW[w]=median(wc[w]); for(const j in byDoy) out.sst90[j]=pct(byDoy[j],0.9);
  return out; };

/* weekly summary (weeks start Monday) */
A.weekly = function(site, daily, clim){
  const weeks={}; const days=Object.keys(daily).sort();
  // marine heatwave: >=5 consecutive days above the day-of-year 90th percentile (Hobday et al. 2016)
  const hot={}; let run=[]; for(const d of days){ const v=daily[d].sst, th=clim&&clim.sst90[doy(d)]; if(v!=null&&th!=null&&v>th) run.push(d); else { if(run.length>=5) run.forEach(x=>hot[x]=1); run=[]; } } if(run.length>=5) run.forEach(x=>hot[x]=1);
  for(const d of days){ const dt=new Date(d+'T00:00:00Z'); dt.setUTCDate(dt.getUTCDate()-((dt.getUTCDay()+6)%7)); const w=dt.toISOString().slice(0,10); (weeks[w]=weeks[w]||[]).push(d); }
  const res=[]; for(const w of Object.keys(weeks).sort()){ const D=weeks[w].map(d=>daily[d]); const col=k=>D.map(x=>x[k]).filter(v=>v!=null);
    const kd=median(col('kd')), chl=median(col('chl')), sst=col('sst'), tz=col('tz'), lm=col('lmod'), o2=col('o2'); const wn=isoWeek(w);
    res.push({ w, nKd: col('kd').length, kd: kd, lsat: kd!=null ? 100*Math.exp(-kd*site.depth) : null, lmod: median(lm),
      tz: tz.length? tz.reduce((s,x)=>s+x,0)/tz.length : null, tzMax: tz.length? Math.max(...tz):null, sst: sst.length? sst.reduce((s,x)=>s+x,0)/sst.length:null,
      hw: weeks[w].filter(d=>hot[d]).length, chl, chlA: (chl!=null&&clim&&clim.chlW[wn])? chl/clim.chlW[wn]:null, kdA: (kd!=null&&clim&&clim.kdW[wn])? kd/clim.kdW[wn]:null,
      o2: o2.length? Math.min(...o2):null }); }
  return res; };
})();
