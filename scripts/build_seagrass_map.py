"""Build notes/seagrass_map.html: official Zostera meadows (Berov et al. 2022) over satellite basemaps."""
import json
gj = open("data/processed/zostera_bulgaria.min.geojson").read()
em = open("data/processed/emodnet_bg004003.min.geojson").read()
html = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bulgarian Seagrass Meadows</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
:root{--bg:#fff;--fg:#111;--panel:rgba(255,255,255,.93)}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#111;--fg:#eee;--panel:rgba(20,20,20,.9)}}
:root[data-theme="dark"]{--bg:#111;--fg:#eee;--panel:rgba(20,20,20,.9)}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif}
#map{position:absolute;inset:0}
.legend{background:var(--panel);color:var(--fg);padding:10px 12px;border-radius:8px;line-height:1.5;max-width:300px}
.sw{display:inline-block;width:14px;height:10px;margin-right:6px;vertical-align:middle}
</style></head><body><div id="map"></div><script>
const data = __GJ__;
const emod = __EM__;
const map = L.map('map').setView([42.418, 27.668], 15);
const s2 = L.tileLayer('https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg',{maxZoom:17,attribution:'Sentinel-2 cloudless 2023 by EOX (contains modified Copernicus Sentinel data)'});
const esri = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Esri World Imagery'}).addTo(map);
const fmt = v => (typeof v==='number') ? (+v.toFixed(2)) : v;
const meadows = L.geoJSON(data,{style:f=>{const gt=f.properties.groundtrth==='yes';
  return {color:gt?'#ffd400':'#ff5ad1',weight:3,dashArray:gt?null:'6 5',fillOpacity:0.08};},
 onEachFeature:(f,l)=>{const p=f.properties;l.bindPopup(`<b>${p.NAME}</b><br>Area: ${fmt(p.area_ha)} ha<br>Depth limit: ${fmt(p.depthlimit)} m<br>Type: ${p.type}<br>Mapped by: ${p.map_method}<br>Dive-verified: <b>${p.groundtrth}</b> (${p.Dive_date})<br>Satellite date: ${p.Sat_date}`);
  l.bindTooltip(p.NAME,{permanent:true,direction:'center',className:''});}}).addTo(map);
const emodL = L.geoJSON(emod,{style:{color:'#39ff14',weight:2,fillColor:'#39ff14',fillOpacity:0.35},
 onEachFeature:(f,l)=>{const p=f.properties;l.bindPopup(`<b>EMODnet BG004003, polygon ${p.polygon}</b><br>Gradina-Zlatna Ribka SCI<br>${p.orig_hab}<br>EUNIS 2022: ${p.hab_type}<br>Confidence score: ${p.sum_conf}/100<br>Mapped by ${p.det_name} (multibeam + satellite, checked by scuba)`);}}).addTo(map);
L.circleMarker([42.3967,27.7127],{radius:7,color:'#00e5ff',weight:3,fill:false}).addTo(map).bindPopup('Our candidate patch (approx., from Copernicus view 2025-09-20)');
L.control.layers({'Esri satellite (sharp)':esri,'Sentinel-2 cloudless 2023':s2},{'Berov 2022 meadows (whole coast)':meadows,'EMODnet BG004003 detailed beds (Sozopol Bay)':emodL}).addTo(map);
const lg=L.control({position:'bottomleft'});lg.onAdd=()=>{const d=L.DomUtil.create('div','legend');d.innerHTML=
 '<b>Zostera seagrass meadows, Bulgaria</b><br><span class="sw" style="border:3px solid #ffd400"></span>Dive-verified<br><span class="sw" style="border:3px dashed #ff5ad1"></span>Satellite-only (not dived)<br><span class="sw" style="background:#39ff14;opacity:.7"></span>EMODnet detailed beds (Gradina-Zlatna Ribka)<br><span class="sw" style="border:3px solid #00e5ff;border-radius:50%"></span>Our candidate patch<br><small>Source: Berov et al. 2022, IBER-BAS, SEANOE doi:10.17882/79590 (CC BY-NC-ND 4.0); EMODnet Seabed Habitats survey BG004003, IBER-BAS (CC BY 4.0). Click a meadow for details.</small>';return d;};lg.addTo(map);
</script></body></html>"""
open("notes/seagrass_map.html","w",encoding="utf-8").write(html.replace("__GJ__", gj).replace("__EM__", em))
print("ok")
