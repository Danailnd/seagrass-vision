//VERSION=3
// Seabed enhancement for shallow Black Sea water.
// Land & clouds (bright in near-infrared B08) -> grey. Water: B4/B3/B2 stretched + gamma to lift dark seabed detail.
function setup(){return{input:["B02","B03","B04","B08"],output:{bands:3}};}
function st(v,lo,hi){return Math.pow(Math.max(0,Math.min(1,(v-lo)/(hi-lo))),0.6);}
function evaluatePixel(s){
  if (s.B08 > 0.06) return [0.85,0.85,0.85];
  return [st(s.B04,0.0,0.04), st(s.B03,0.0,0.07), st(s.B02,0.0,0.08)];
}
