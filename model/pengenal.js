/* Mesin pengenal lagu, dipindah dari proyek "sekawan":
   - drum: model ADTOF Frame_RNN (Zehren, Alunno & Bientinesi; CC BY-NC-SA 4.0, non-komersial), jalan di browser
     (spektrogram & GRU di JavaScript, konvolusi di GPU lewat TensorFlow.js); ride vs crash dibedakan dengan
     pengklasifikasi kecil, tom dibagi 3 menurut tinggi nadanya.
   - kunci gitar: madmom deep chroma + CRF.
   - vokal: U-Net vokal Spleeter (Deezer, MIT).
   - bagian lagu: kekerasan rata-rata 8 detik (0 = tenang, 1 = reff). */
const clamp=(v,a=0,b=1)=>Math.max(a,Math.min(b,v));
/* ================= MODEL ADTOF (Zehren, Alunno & Bientinesi; CC BY-NC-SA 4.0) =================
   CNN 4 lapis + 3 lapis BiGRU, dilatih dari 359 jam musik sungguhan. Konvolusi di GPU (TensorFlow.js),
   spektrogram & GRU dalam JavaScript. */
const ADT={N:2048,HOP:441,SR:44100,THR:[.22,.24,.58,.22,.30],MAN:{"c00w": [0, [3, 3, 1, 32]], "c00b": [288, [32]], "c00k": [320, [32]], "c00o": [352, [32]], "c03w": [384, [3, 3, 32, 32]], "c03b": [9600, [32]], "c03k": [9632, [32]], "c03o": [9664, [32]], "c10w": [9696, [3, 3, 32, 64]], "c10b": [28128, [64]], "c10k": [28192, [64]], "c10o": [28256, [64]], "c13w": [28320, [3, 3, 64, 64]], "c13b": [65184, [64]], "c13k": [65248, [64]], "c13o": [65312, [64]], "g0fWi": [65376, [640, 180]], "g0fbi": [180576, [180]], "g0fWh": [180756, [180, 60]], "g0fbh": [191556, [180]], "g0rWi": [191736, [640, 180]], "g0rbi": [306936, [180]], "g0rWh": [307116, [180, 60]], "g0rbh": [317916, [180]], "g1fWi": [318096, [120, 180]], "g1fbi": [339696, [180]], "g1fWh": [339876, [180, 60]], "g1fbh": [350676, [180]], "g1rWi": [350856, [120, 180]], "g1rbi": [372456, [180]], "g1rWh": [372636, [180, 60]], "g1rbh": [383436, [180]], "g2fWi": [383616, [120, 180]], "g2fbi": [405216, [180]], "g2fWh": [405396, [180, 60]], "g2fbh": [416196, [180]], "g2rWi": [416376, [120, 180]], "g2rbi": [437976, [180]], "g2rWh": [438156, [180, 60]], "g2rbh": [448956, [180]], "oW": [449136, [120, 5]], "ob": [449736, [5]]},CY:{"w":[-0.09241,-0.12785,-0.16802,-0.10765,-0.13819,-0.07052,-0.11352,-0.03103,0.08223,0.08938,-0.05055,0.0071,-0.13464,-0.11485,-0.15234,-0.11826,-0.02401,-0.05465,-0.17751,-0.21111,-0.00784,0.04034,-0.01685,-0.15999,-0.07311,-0.04654,-0.0199,-0.06799,-0.09039,0.03731,0.09714,0.05608,-0.01494,0.02762,0.11077,0.10053,0.06957,0.15702,0.22667,0.20365,0.1197,0.16051,0.20573,0.18141,0.13337,0.09331,0.06101,0.04851,0.04566,0.04277,0.04848,0.0535,0.05437,0.03481,0.06351,0.19018,0.02903,0.09024,0.11648,0.01232,0.03035,0.05833,0.00926,0.01792,0.05427,-0.16573,0.01104,0.04175,0.07297,0.00699,-0.05257,-0.04351,0.07646,0.12273,-0.0117,-0.10222,-0.26477,-0.05364,-0.10295,-0.2197,-0.30773,-0.23363,-0.22293,-0.37666,-0.29375,-0.19628,-0.20928,-0.22522,-0.23254,-0.24214,-0.18403,-0.21581,-0.23602,-0.22806,-0.19814,-0.23754,-0.24681,-0.16684,-0.11658,-0.0793,-0.03723,-0.0251,-0.01771,-0.01488,-0.01681,-0.02459,-0.0242,-0.01003,-0.83099],"b":0.26896},W:null,T:null};
function loadScript(src){return new Promise((ok,no)=>{const e=document.createElement('script');e.src=src;e.onload=ok;e.onerror=()=>no(new Error('gagal memuat '+src));document.head.appendChild(e)})}
async function adtReady(){
  if(!window.tf)await loadScript(window.__TFURL||'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js');
  if(!ADT.T){try{await tf.setBackend('webgl')}catch(e){}await tf.ready();
    if(!ADT.W){if(!window.__ADTOF_B64)await loadScript('model/adtof-weights.js');const bs=atob(window.__ADTOF_B64),u=new Uint8Array(bs.length);for(let i=0;i<bs.length;i++)u[i]=bs.charCodeAt(i);ADT.W=new Float32Array(u.buffer);delete window.__ADTOF_B64}
    const P=n=>{const [o,sh]=ADT.MAN[n];return ADT.W.subarray(o,o+sh.reduce((a,b)=>a*b,1))};ADT.P=P;ADT.T={};
    for(const n in ADT.MAN)if(n[0]==='c')ADT.T[n]=tf.tensor(P(n),ADT.MAN[n][1]);
    for(let l=0;l<3;l++)for(const d of 'fr'){ADT.T[`g${l}${d}Wi`]=tf.tensor(P(`g${l}${d}Wi`),ADT.MAN[`g${l}${d}Wi`][1]);ADT.T[`g${l}${d}bi`]=tf.tensor(P(`g${l}${d}bi`))}
  }
}
const FB=(()=>{const N=2048,SR=44100,fq=[];for(let f=20;f<=20000*(1+1e-12);f*=2**(1/12))fq.push(f);
  const bins=[];let last=-1;for(const f of fq){const b=Math.max(0,Math.min(N/2-1,Math.round(f*N/SR)));if(b>last){bins.push(b);last=b}}
  const out=[];for(let i=0;i<bins.length-2;i++){const l=bins[i],c=bins[i+1],r=bins[i+2],w=new Float32Array(Math.max(1,r-l));
    if(r-l<2)w[0]=1;else{for(let b=l;b<c;b++)w[b-l]=(b-l)/(c-l);w[c-l]=1;for(let b=c+1;b<Math.min(r,N/2);b++)w[b-l]=(r-b)/(r-c)}
    let s=0;for(const v of w)s+=v;if(s>0)for(let k=0;k<w.length;k++)w[k]/=s;out.push({s:l,w})}return out})();
const F2=(()=>{const N=2048,rev=new Uint16Array(N),cs=new Float64Array(N/2),sn=new Float64Array(N/2),win=new Float32Array(N);
  for(let i=0;i<N;i++){let r=0;for(let b=1,j=i;b<N;b<<=1,j>>=1)r=(r<<1)|(j&1);rev[i]=r;win[i]=.5-.5*Math.cos(2*Math.PI*i/(N-1))}
  for(let i=0;i<N/2;i++){cs[i]=Math.cos(-2*Math.PI*i/N);sn[i]=Math.sin(-2*Math.PI*i/N)}
  return{win,run(re,im){for(let i=0;i<N;i++){const j=rev[i];if(j>i){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
    for(let size=2;size<=N;size<<=1){const h=size>>1,st=N/size;for(let i=0;i<N;i+=size)for(let k=0;k<h;k++){const a=i+k,b=a+h,c=cs[k*st],s=sn[k*st],tr=re[b]*c-im[b]*s,ti=re[b]*s+im[b]*c;re[b]=re[a]-tr;im[b]=im[a]-ti;re[a]+=tr;im[a]+=ti}}}}})();
const yieldUI=()=>new Promise(r=>setTimeout(r,0));
/* ================= PENGENAL KUNCI GITAR (madmom deep chroma + CRF, dipindah ke JS) ================= */
const CHD={};let CHORDS=[];
const NOTE=['A','A#','B','C','C#','D','D#','E','F','F#','G','G#'];
function mkFFT(N){const rev=new Uint32Array(N),cs=new Float64Array(N/2),sn=new Float64Array(N/2),lg=Math.log2(N);
  for(let i=0;i<N;i++){let r=0;for(let b=0,j=i;b<lg;b++,j>>=1)r=(r<<1)|(j&1);rev[i]=r}
  for(let i=0;i<N/2;i++){cs[i]=Math.cos(-2*Math.PI*i/N);sn[i]=Math.sin(-2*Math.PI*i/N)}
  return(re,im)=>{for(let i=0;i<N;i++){const j=rev[i];if(j>i){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
    for(let size=2;size<=N;size<<=1){const h=size>>1,st=N/size;for(let i=0;i<N;i+=size)for(let k=0;k<h;k++){const a=i+k,b=a+h,c=cs[k*st],s=sn[k*st],tr=re[b]*c-im[b]*s,ti=re[b]*s+im[b]*c;re[b]=re[a]-tr;im[b]=im[a]-ti;re[a]+=tr;im[a]+=ti}}}}
function f16(u){const o=new Float32Array(u.length);for(let i=0;i<u.length;i++){const h=u[i],s=h&0x8000?-1:1,e=(h>>10)&31,m=h&1023;o[i]=e===0?s*m*2**-24:e===31?(m?NaN:s*Infinity):s*(1+m/1024)*2**(e-15)}return o}
const b64u8=b=>{const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return u};
async function chordAnalyze(ab,prog){
  if(!window.__CHORD)await loadScript('model/chord.js');
  if(!CHD.W){const M=window.__CHORD;CHD.W=f16(new Uint16Array(b64u8(M.w16).buffer));CHD.man=M.man;CHD.fbw=new Float32Array(b64u8(M.fbw).buffer);CHD.fb=M.fb;CHD.crf=M.crf;CHD.fft=mkFFT(8192)}
  const P=n=>{const [o,l]=CHD.man[n];return CHD.W.subarray(o,o+l)};
  const n=Math.ceil(ab.duration*44100),oc=new OfflineAudioContext(1,n,44100),src=oc.createBufferSource();src.buffer=ab;src.connect(oc.destination);src.start();
  const x=(await oc.startRendering()).getChannelData(0);
  const N=8192,H=4410,T=Math.ceil(x.length/H),NB=CHD.fb.length,S=new Float32Array(T*NB),re=new Float64Array(N),im=new Float64Array(N),win=new Float32Array(N);
  for(let i=0;i<N;i++)win[i]=.5-.5*Math.cos(2*Math.PI*i/(N-1));
  for(let t=0;t<T;t++){const o=Math.floor(t*H)-N/2;for(let i=0;i<N;i++){const j=o+i;re[i]=(j>=0&&j<x.length?x[j]:0)*win[i];im[i]=0}
    CHD.fft(re,im);let q=0;
    for(let b=0;b<NB;b++){const [st,len]=CHD.fb[b];let s=0;for(let k=0;k<len;k++){const r=re[st+k],m=im[st+k];s+=CHD.fbw[q+k]*Math.sqrt(r*r+m*m)}q+=len;S[t*NB+b]=Math.log10(1+s)}
    if(t%40===0){prog(.6*t/T);await yieldUI()}}
  /* DNN: 15 frame konteks -> 12 chroma */
  const L=[0,1,2,3].map(i=>({W:P('W'+i),b:P('b'+i),n:CHD.man['b'+i][1]}));const inp=new Float32Array(15*NB),chroma=new Float32Array(T*12);let a=new Float32Array(256),z=new Float32Array(256);
  for(let t=0;t<T;t++){inp.fill(0);for(let k=0;k<15;k++){const f=t-7+k;if(f>=0&&f<T)inp.set(S.subarray(f*NB,f*NB+NB),k*NB)}
    let v=inp;for(let li=0;li<4;li++){const{W,b,n}=L[li],m=v.length,out=li%2?z:a;for(let j=0;j<n;j++)out[j]=b[j];
      for(let i=0;i<m;i++){const xi=v[i];if(xi===0)continue;const r=i*n;for(let j=0;j<n;j++)out[j]+=xi*W[r+j]}
      if(li<3)for(let j=0;j<n;j++){if(out[j]<0)out[j]=0}else for(let j=0;j<n;j++)chroma[t*12+j]=1/(1+Math.exp(-out[j]));v=out.subarray(0,n)}
    if(t%60===0){prog(.6+.35*t/T);await yieldUI()}}
  /* CRF Viterbi: 0-11 mayor (mulai A), 12-23 minor, 24 = tanpa chord */
  const{A,pi,c,tau,W}=CHD.crf,K=25,bt=new Uint8Array(T*K);let vit=Float64Array.from(pi),nv=new Float64Array(K);
  for(let t=0;t<T;t++){for(let j=0;j<K;j++){let best=-Infinity,bi=0;for(let i=0;i<K;i++){const v=vit[i]+A[i][j];if(v>best){best=v;bi=i}}bt[t*K+j]=bi;
      let o=0;for(let q=0;q<12;q++)o+=chroma[t*12+q]*W[q][j];nv[j]=c[j]+o+best}const tmp=vit;vit=nv;nv=tmp}
  for(let j=0;j<K;j++)vit[j]+=tau[j];let y=0;for(let j=1;j<K;j++)if(vit[j]>vit[y])y=j;
  const lab=new Uint8Array(T);lab[T-1]=y;for(let t=T-1;t>0;t--)lab[t-1]=bt[t*K+lab[t]];
  const seg=[];for(let t=0;t<T;t++){const l=lab[t];if(!seg.length||seg[seg.length-1].id!==l)seg.push({t0:t/10,t1:(t+1)/10,id:l});else seg[seg.length-1].t1=(t+1)/10}
  prog(1);if(window.__chordDebug)window.__chordDebug={chroma,lab};
  return seg.map(g=>({t0:g.t0,t1:g.t1,id:g.id,root:g.id<24?g.id%12:-1,min:g.id>=12&&g.id<24,name:g.id===24?'N':NOTE[g.id%12]+(g.id>=12?'m':'')}));
}
/* bagian lagu: kekerasan rata-rata 8 detik, dinormalkan per lagu -> 0 (tenang) .. 1 (reff) */
let SECS=[];const SEC={v:.5};
function sectionAnalyze(ab){
  const sr=ab.sampleRate,hop=Math.round(sr*.5),n=Math.floor(ab.length/hop),L=ab.getChannelData(0),R=ab.numberOfChannels>1?ab.getChannelData(1):L,db=new Float32Array(n);
  for(let i=0;i<n;i++){let s=0;for(let j=i*hop;j<(i+1)*hop;j+=4){const v=(L[j]+R[j])*.5;s+=v*v}db[i]=10*Math.log10(s/(hop/4)+1e-9)}
  const sm=new Float32Array(n),W=8;for(let i=0;i<n;i++){let s=0,c=0;for(let j=i-W;j<=i+W;j++)if(j>=0&&j<n){s+=db[j];c++}sm[i]=s/c}
  const so=Array.from(sm).sort((a,b)=>a-b),lo=so[Math.floor(n*.2)]||0,hi=so[Math.floor(n*.85)]||1;
  return Array.from(sm,(v,i)=>({t0:i*.5,t1:i*.5+.5,v:clamp((v-lo)/Math.max(1,hi-lo))}))}
function secAt(t){if(!SECS.length)return .5;let lo=0,hi=SECS.length-1;while(lo<hi){const m=(lo+hi+1)>>1;if(SECS[m].t0<=t)lo=m;else hi=m-1}return SECS[lo].v}

/* ================= PENDETEKSI VOKAL (jaringan U-Net vokal dari Spleeter, Deezer, lisensi MIT) =================
   Memperkirakan berapa bagian energi lagu yang berasal dari suara penyanyi, tiap ~23 ms. */
const VSEP={};let VOX=[];
async function vocAnalyze(ab,prog){
  if(!window.tf)await loadScript(window.__TFURL||'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js');
  if(!window.__VOC)await loadScript('model/vocal.js');
  if(!VSEP.W){await tf.ready();const M=window.__VOC,buf=b64u8(M.b64).buffer,G=n=>{const [o,sh,dt]=M.man[n],len=sh.reduce((a,b)=>a*b,1);return{a:dt==='int8'?new Int8Array(buf,o,len):new Float32Array(buf,o,len),sh}};
    const deq=(n,ax)=>{const{a,sh}=G(n),s=G(n+'s').a,f=new Float32Array(a.length);let st=1;for(let d=sh.length-1;d>ax;d--)st*=sh[d];const C=sh[ax];for(let i=0;i<a.length;i++)f[i]=a[i]*s[Math.floor(i/st)%C];return tf.tensor(f,sh)};
    VSEP.W={};for(let j=0;j<7;j++){VSEP.W['c'+j]=deq('c'+j,3);VSEP.W['c'+j+'b']=tf.tensor1d(G('c'+j+'b').a)}
    for(let j=0;j<6;j++){VSEP.W['t'+j]=deq('t'+j,2);VSEP.W['t'+j+'b']=tf.tensor1d(G('t'+j+'b').a)}
    for(let j=0;j<12;j++){VSEP.W['n'+j+'s']=tf.tensor1d(G('n'+j+'s').a);VSEP.W['n'+j+'o']=tf.tensor1d(G('n'+j+'o').a)}
    delete window.__VOC;VSEP.fft=mkFFT(4096)}
  const W=VSEP.W,bn=(x,j)=>x.mul(W['n'+j+'s']).add(W['n'+j+'o']);
  const unet=arr=>tf.tidy(()=>{const x=tf.tensor4d(arr,[1,512,1024,2]),cs=[];let h=x;
    for(let j=0;j<6;j++){const c=tf.conv2d(h,W['c'+j],2,'same').add(W['c'+j+'b']);cs.push(c);h=tf.leakyRelu(bn(c,j),.2)}
    h=cs[5];for(let j=0;j<5;j++){const [b,hh,ww]=h.shape,u=bn(tf.relu(tf.conv2dTranspose(h,W['t'+j],[b,hh*2,ww*2,W['t'+j].shape[2]],2,'same').add(W['t'+j+'b'])),6+j);h=tf.concat([cs[4-j],u],-1)}
    const [b,hh,ww]=h.shape,u=bn(tf.relu(tf.conv2dTranspose(h,W.t5,[b,hh*2,ww*2,1],2,'same').add(W.t5b)),11);
    const m=tf.sigmoid(tf.conv2d(u,W.c6,1,'same','NHWC',2).add(W.c6b));return m.mul(x).square().sum([2,3])});
  const n=Math.ceil(ab.duration*44100),oc=new OfflineAudioContext(2,n,44100),src=oc.createBufferSource();src.buffer=ab;src.connect(oc.destination);src.start();
  const rb=await oc.startRendering(),ch=[rb.getChannelData(0),rb.getChannelData(1)],N=4096,H=1024,T=Math.ceil(n/H),win=new Float32Array(N);
  for(let i=0;i<N;i++)win[i]=.5-.5*Math.cos(2*Math.PI*i/N);
  const re=new Float64Array(N),im=new Float64Array(N),CH=512,X=new Float32Array(CH*1024*2),em=new Float32Array(T),ev=new Float32Array(T);
  for(let c0=0;c0<T;c0+=CH){X.fill(0);
    for(let t=c0;t<Math.min(T,c0+CH);t++)for(let c=0;c<2;c++){const x=ch[c],o=t*H;for(let i=0;i<N;i++){const j=o+i;re[i]=j<n?x[j]*win[i]:0;im[i]=0}VSEP.fft(re,im);
      let e=0;for(let k=0;k<1024;k++){const v=Math.hypot(re[k],im[k]);X[((t-c0)*1024+k)*2+c]=v;e+=v*v}em[t]+=e}
    const d=await gpuTry(()=>unet(X));for(let t=c0;t<Math.min(T,c0+CH);t++)ev[t]=d[t-c0];
    prog(Math.min(1,(c0+CH)/T));await yieldUI()}
  const r=Array.from(ev,(v,i)=>v/(em[i]+1e-9));if(window.__vocDebug)window.__vocDebug=r;
  const out=[];for(let i=0;i<T;i+=5){let s=0,c=0;for(let j=i-10;j<=i+10;j++)if(j>=0&&j<T){s+=r[j];c++}out.push(clamp((s/c-.08)/.12))}
  return out} /* satu nilai tiap 5 frame (~0,116 dtk): 0 = hanya musik, 1 = ada vokal */
window.__voxGet=()=>VOX;
function voxAt(t){if(VOX===null)return 1;if(!VOX.length)return 0;const i=Math.round(t*44100/1024/5);return VOX[Math.max(0,Math.min(VOX.length-1,i))]}
function chordAt(t){if(!CHORDS.length)return null;let lo=0,hi=CHORDS.length-1;while(lo<hi){const m=(lo+hi+1)>>1;if(CHORDS[m].t0<=t)lo=m;else hi=m-1}const g=CHORDS[lo];return t<g.t1+.05&&g.root>=0?g:null}

async function adtSpectro(x,prog){
  const N=2048,H=441,T=1+Math.floor(x.length/H),S=new Float32Array(T*84),re=new Float64Array(N),im=new Float64Array(N),mag=new Float32Array(N/2);
  for(let t=0;t<T;t++){const o=t*H-N/2;for(let i=0;i<N;i++){const j=o+i;re[i]=(j>=0&&j<x.length?x[j]:0)*F2.win[i];im[i]=0}
    F2.run(re,im);for(let k=0;k<N/2;k++)mag[k]=Math.sqrt(re[k]*re[k]+im[k]*im[k]);
    for(let b=0;b<84;b++){const f=FB[b];let s=0;for(let k=0;k<f.w.length;k++)s+=f.w[k]*mag[f.s+k];S[t*84+b]=Math.log10(1+s)}
    if(t%1500===0){prog(.15*t/T);await yieldUI()}}
  return{S,T};
}
function cnn(Sc,len,mk){const Tn=ADT.T;return tf.tidy(()=>{let x=tf.tensor4d(Sc,[1,len,84,1]);const m=tf.tensor4d(mk,[1,len,1,1]);
  for(const bi of [0,1]){for(const ci of [0,3]){const p=`c${bi}${ci}`;x=tf.conv2d(x,Tn[p+'w'],1,'same').add(Tn[p+'b']).relu().mul(Tn[p+'k']).add(Tn[p+'o']).mul(m)}
    if(bi===1)x=tf.pad(x,[[0,0],[0,0],[1,1],[0,0]]);x=tf.maxPool(x,[1,3],[1,3],'valid')}
  return x.reshape([len,640])})}
const sg=v=>1/(1+Math.exp(-v));
function gruDir(gi,T,Wh,bh,rev,out,off){
  const h=new Float32Array(60),gh=new Float32Array(180);
  for(let q=0;q<T;q++){const t=rev?T-1-q:q,g=t*180;
    for(let j=0;j<180;j++){let s=bh[j];const r=j*60;for(let k=0;k<60;k++)s+=Wh[r+k]*h[k];gh[j]=s}
    for(let k=0;k<60;k++){const r=sg(gi[g+k]+gh[k]),z=sg(gi[g+60+k]+gh[60+k]),n=Math.tanh(gi[g+120+k]+r*gh[120+k]);h[k]=(1-z)*n+z*h[k];out[t*120+off+k]=h[k]}}
}
async function gpuTry(fn){ /* bila GPU gagal (shader/memori), ulangi di CPU */
  try{const y=fn(),d=await y.data();y.dispose();return d}
  catch(err){if(tf.getBackend()==='cpu')throw err;console.warn('GPU gagal, pindah ke CPU',err);await tf.setBackend('cpu');await tf.ready();
    for(const n in ADT.T)ADT.T[n]=tf.tensor(ADT.P(n),ADT.MAN[n][1].length>1||n[0]==='c'?ADT.MAN[n][1]:undefined);
    const y=fn(),d=await y.data();y.dispose();return d}}
async function proj(Hm,T,dim,l,d){const out=new Float32Array(T*180),CH=2000,buf=new Float32Array(CH*dim);
  for(let s=0;s<T;s+=CH){const n=Math.min(CH,T-s);buf.fill(0);buf.set(Hm.subarray(s*dim,(s+n)*dim));
    const r=await gpuTry(()=>tf.tidy(()=>tf.matMul(tf.tensor2d(buf,[CH,dim]),ADT.T[`g${l}${d}Wi`]).add(ADT.T[`g${l}${d}bi`])));out.set(r.subarray(0,n*180),s*180)}
  return out}
async function adtAnalyze(ab,prog){
  const n=Math.ceil(ab.duration*44100),oc=new OfflineAudioContext(1,n,44100),src=oc.createBufferSource();src.buffer=ab;src.connect(oc.destination);src.start();
  const x=(await oc.startRendering()).getChannelData(0);
  const{S,T}=await adtSpectro(x,prog);
  let Hm=new Float32Array(T*640);const CH=1500,PD=6,LN=CH+2*PD,buf=new Float32Array(LN*84),mk=new Float32Array(LN);
  for(let s=0;s<T;s+=CH){ /* potongan berukuran tetap: shader GPU cukup dikompilasi sekali */
    buf.fill(0);mk.fill(0);const a=s-PD;for(let i=0;i<LN;i++){const f=a+i;if(f>=0&&f<T){buf.set(S.subarray(f*84,f*84+84),i*84);mk[i]=1}}
    const d=await gpuTry(()=>cnn(buf,LN,mk)),e=Math.min(T,s+CH);Hm.set(d.subarray(PD*640,(PD+e-s)*640),s*640);prog(.15+.35*e/T);await yieldUI()}
  let dim=640;
  for(let l=0;l<3;l++){const out=new Float32Array(T*120);
    for(const [d,rev,off] of [['f',false,0],['r',true,60]]){const gi=await proj(Hm,T,dim,l,d);gruDir(gi,T,ADT.P(`g${l}${d}Wh`),ADT.P(`g${l}${d}bh`),rev,out,off);prog(.5+.5*(l*2+(rev?2:1))/6);await yieldUI()}
    Hm=out;dim=120}
  const oW=ADT.P('oW'),ob=ADT.P('ob'),act=new Float32Array(T*5);
  for(let t=0;t<T;t++)for(let c=0;c<5;c++){let s=ob[c];for(let k=0;k<120;k++)s+=Hm[t*120+k]*oW[k*5+c];act[t*5+c]=sg(s)}
  return{kind:'adtof',S,T,act};
}
function adtPeaks(act,T,c,th){
  const a=i=>act[Math.max(0,Math.min(T-1,i))*5+c],proc=new Float32Array(T);
  let s=0;for(let i=-10;i<=1;i++)s+=a(i);
  for(let f=0;f<T;f++){proc[f]=Math.max(0,a(f)-s/12);s+=a(f+2)-a(f-10)}
  const pr=i=>proc[Math.max(0,Math.min(T-1,i))],out=[];let grp=[];
  for(let f=0;f<T;f++){const wm=Math.max(pr(f-2),pr(f-1),pr(f),pr(f+1));
    if(proc[f]>=wm&&proc[f]>=th){if(grp.length&&f-grp[grp.length-1]>2){out.push(grp.reduce((m,i)=>proc[i]>proc[m]?i:m));grp=[]}grp.push(f)}}
  if(grp.length)out.push(grp.reduce((m,i)=>proc[i]>proc[m]?i:m));return out}
function adtPick(Fe,sens){
  const{S,T,act}=Fe,k=1+(5-sens)*.08,ev=[],Sv=(f,b)=>S[Math.max(0,Math.min(T-1,f))*84+b];
  const names=['kick','snare','tom','hat','cym'];
  const fr=names.map((_,c)=>adtPeaks(act,T,c,ADT.THR[c]*k));
  fr.forEach((fs,c)=>{for(const f of fs){const v=clamp(.35+act[f*5+c]*.75),t=f/100;
    if(c===4){let nb=9;for(const g of fs)if(g!==f)nb=Math.min(nb,Math.abs(g-f)/100);
      let z=ADT.CY.b,w=ADT.CY.w,i=0;for(let b=30;b<84;b++)z+=w[i++]*(Sv(f+1,b)-Sv(f-2,b));for(let b=30;b<84;b++)z+=w[i++]*(Sv(f+25,b)-Sv(f+1,b));z+=w[i]*Math.min(nb,2);
      ev.push({t,d:z>0?'ride':'crash',v:z>0?v*.8:1})}
    else if(c===2){let sw=0,sp=0;for(let b=0;b<=40;b++){const p=Sv(f+2,b);sw+=p*b;sp+=p}ev.push({t,d:'tom',v,c:sp>0?sw/sp:0})}
    else ev.push({t,d:names[c],v})}});
  const tm=ev.filter(e=>e.d==='tom');if(tm.length){const cs=tm.map(e=>e.c).sort((a,b)=>a-b),q1=cs[Math.floor(cs.length/3)],q2=cs[Math.floor(cs.length*2/3)];for(const e of tm){e.d=e.c>=q2?'tom1':e.c>=q1?'tomm':'tom2';delete e.c}}
  return ev.sort((a,b)=>a.t-b.t);
}

