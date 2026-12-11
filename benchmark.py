"""Public-only full-band VocalSet benchmark, fixed SJ9a protocol."""
import base64, hashlib, json, os, pickletools, platform, time, traceback, urllib.request, zipfile
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly
import scipy
import soundfile as sf
import torch
from demucs.htdemucs import HTDemucs
from demucs.apply import apply_model
from demucs.states import load_model
from importlib.metadata import version

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'inputs'
OUT=ROOT/'evidence'
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
BASE='https://raw.githubusercontent.com/mblackman/vocalset-vowel-voicebanks/c48ab544e94e9788fec11be52b365026bb4a017c/source/vocalset/'
API='https://api.github.com/repos/mblackman/vocalset-vowel-voicebanks/git/blobs/'
CASES=[
 dict(id='m1',name='m1_long_straight_a.wav',blob='b3bfef541e00ea71a9da01c46156e8a006da44d1',bytes=897668,source_samples=448812,snr=0,background='sparse_target'),
 dict(id='m2',name='m2_long_straight_e.wav',blob='568bb40aadb570eb0641968fd1723e8f2fe6a45e',bytes=846106,source_samples=423031,snr=-6,background='changing_background')]
NAME='955717e8-8726e21a.th'
EXPECTED='8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4'
SOURCES=[
 'https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/'+NAME,
 'https://huggingface.co/Politrees/UVR_resources/resolve/246dc71119f4daec896e7f380410e5abd2e188e9/Demucs_models/'+NAME,
 'https://huggingface.co/adepusricharan/Demucs-v4/resolve/d8da960b3245f2b0d8a44d737cbc66f56123f896/'+NAME]
SR=16000; N=24*SR
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,obj):
    p=OUT/name
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def rms(x): return float(np.sqrt(np.mean(x*x)))
def normalized(x,level): return x*(level/max(rms(x),1e-30))
def db(r): return float(10*np.log10(max(float(r),1e-30)))
def metrics(y,s,mix):
    if np.dot(s,s)<1e-20:
        v=db(np.dot(y,y)/np.dot(mix,mix)); return {'false_foreground_db':v,'pass':v<=-20}
    def si(z):
        gain=float(np.dot(z,s)/np.dot(s,s)); p=gain*s; e=z-p
        if np.dot(p,p)<1e-20:return -300.,gain
        return db(np.dot(p,p)/max(np.dot(e,e),1e-30)),gain
    v,g=si(y); b,_=si(mix)
    return {'mixture_si_sdr_db':b,'output_si_sdr_db':v,'improvement_db':v-b,'target_projection_gain':g,'pass':bool(v>=8 and v-b>=6 and .5<=g<=1.5)}
def backgrounds():
    # Same background operations and RNG sequence as frozen probe.py.
    rng=np.random.default_rng(81092026)
    t=np.arange(2*SR)/SR
    bg=sum(np.sin(2*np.pi*f*t+p)*a for f,p,a in [(110,.4,.4),(220,1.1,.2),(330,1.7,.13),(440,.3,.08),(660,1.8,.07)])
    bg*=.75+.25*np.cos(2*np.pi*t)
    bg+=rng.normal(0,.03,len(t))*np.exp(-18*np.mod(t,.5))
    bg=normalized(bg,.12)
    back=np.tile(bg,12)
    variant=back.copy(); z=np.arange(N//2)/SR
    variant[N//2:]=normalized(.6*variant[N//2:]+.25*np.sin(2*np.pi*277*z)+.10*np.sin(2*np.pi*415*z),.12)
    return {'sparse_target':back,'changing_background':variant}
class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if not newurl.startswith('https://'): raise ValueError('non-HTTPS redirect')
        return super().redirect_request(req,fp,code,msg,headers,newurl)
def get(url,limit):
    req=urllib.request.Request(url,headers={'User-Agent':'FTSJM-public-benchmark/1.0','Accept-Encoding':'identity','Accept':'application/vnd.github+json' if 'api.github.com' in url else '*/*'})
    with urllib.request.build_opener(HTTPSOnly()).open(req,timeout=30) as r:
        if not r.geturl().startswith('https://'): raise ValueError('non-HTTPS response')
        b=r.read(limit+1)
        if len(b)>limit: raise ValueError('size limit')
        return b
def wav(c,receipts):
    attempts=[]; b=None
    for url,typ in [(BASE+c['name'],'raw'),(API+c['blob'],'json')]:
        try:
            data=get(url,c['bytes'] if typ=='raw' else 2*c['bytes']+65536)
            if typ=='json':
                obj=json.loads(data)
                if obj['sha']!=c['blob'] or obj['size']!=c['bytes'] or obj['encoding']!='base64':raise ValueError('metadata')
                data=base64.b64decode(''.join(obj['content'].split()),validate=True)
            if len(data)!=c['bytes'] or hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!=c['blob']:raise ValueError('Git blob mismatch')
            b=data; attempts.append(dict(url=url,status='verified'));break
        except Exception as e: attempts.append(dict(url=url,status='failed',error_type=type(e).__name__))
    receipt=dict(file=c['name'],expected_git_blob=c['blob'],attempts=attempts)
    receipts.append(receipt);save('acquisition.json',receipts)
    if b is None:raise RuntimeError('public WAV unavailable: '+c['name'])
    p=DATA/c['name'];p.write_bytes(b)
    info=sf.info(p);v,sr=sf.read(p,always_2d=True,dtype='float64')
    if sr!=44100 or v.shape!=(c['source_samples'],1) or info.subtype!='PCM_16' or info.format!='WAV':raise ValueError('unexpected original PCM format')
    start=(len(v)-8*sr)//2
    receipt.update(sha256=sha(p),bytes=len(b),format=info.format,subtype=info.subtype,samplerate=sr,samples=len(v),channels=1,crop_start_sample=start,crop_samples=8*sr)
    save('acquisition.json',receipts)
    return v[start:start+8*sr,0]
def model_load(receipts):
    attempts=[];b=None
    for url in SOURCES:
        try:
            data=get(url,96*1024*1024)
            if hashlib.sha256(data).hexdigest()!=EXPECTED:raise ValueError('checkpoint digest mismatch')
            b=data;attempts.append(dict(url=url,status='verified'));break
        except Exception as e:attempts.append(dict(url=url,status='failed',error_type=type(e).__name__))
    receipt=dict(file=NAME,expected_sha256=EXPECTED,attempts=attempts)
    receipts.append(receipt);save('acquisition.json',receipts)
    if b is None:raise RuntimeError('public checkpoint unavailable')
    p=DATA/NAME;p.write_bytes(b);del b
    if sha(p)!=EXPECTED:raise ValueError('checkpoint digest mismatch on disk')
    with zipfile.ZipFile(p) as z:
        if z.testzip() is not None:raise ValueError('checkpoint ZIP CRC')
        glob=sorted({a for op,a,pos in pickletools.genops(z.read('archive/data.pkl')) if op.name=='GLOBAL'})
        count=len(z.namelist())
    allowed=[HTDemucs,Fraction,np.dtype,(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtypes.Float64DType,np.dtypes.Float32DType,np.dtypes.Int64DType,np.dtypes.Int32DType]
    with torch.serialization.safe_globals(allowed):
        pkg=torch.load(p,map_location='cpu',weights_only=True)
    if pkg['klass'] is not HTDemucs or pkg['state'].get('__quantized'):raise ValueError('unexpected model')
    model=load_model(pkg,strict=True).eval()
    if model.sources!=['drums','bass','other','vocals'] or model.samplerate!=44100 or model.audio_channels!=2:raise ValueError('model spec mismatch')
    receipt.update(sha256=sha(p),bytes=p.stat().st_size,weights_only=True,zip_members=count,pickle_globals=glob,sources=model.sources)
    save('acquisition.json',receipts)
    return model
def main():
    torch.set_num_threads(3);torch.set_num_interop_threads(1);torch.manual_seed(0)
    receipts=[];start=time.monotonic()
    out=dict(scope='original full-band central 8s recorded sustained vowels with fixed synthetic interference',head=os.environ.get('GITHUB_SHA'),run_id=os.environ.get('GITHUB_RUN_ID'),run_attempt=os.environ.get('GITHUB_RUN_ATTEMPT'),code_sha256=sha(Path(__file__)),protocol_sha256=sha(ROOT/'README.md'),model_sha256=EXPECTED,training_overlap='unknown',reference_inference=False,versions={k:version(k) for k in ['torch','torchaudio','demucs','numpy','scipy','soundfile']},python=platform.python_version(),platform=platform.platform(),settings=dict(device='cpu',threads=3,interop_threads=1,seed=0,shifts=0,split=True,overlap=.25,segment=4.,num_workers=0),cases=[],execution='started')
    save('full_results.json',out)
    try:
        targets={c['id']:wav(c,receipts) for c in CASES}
        model=model_load(receipts);fixtures=backgrounds();sr=44100
        for c in CASES:
            s=targets[c['id']];sl=slice(0,8*sr)
            S=np.stack([s,s]);raw=fixtures[c['background']];raw=raw[:8*SR] if c['id']=='m1' else raw[-8*SR:]
            b=resample_poly(raw,441,160);B=np.stack([b,.85*b]);B*=rms(S[:,sl])/rms(B[:,sl])*10**(-c['snr']/20)
            X=S+B;scale=max(1.,np.max(abs(X)));S/=scale;B/=scale;X/=scale
            t=time.monotonic()
            with torch.inference_mode():
                y=apply_model(model,torch.from_numpy(X[None].astype('float32')),shifts=0,split=True,overlap=.25,segment=4.,device='cpu',num_workers=0,progress=False)[0].numpy()
            if y.shape!=(4,2,8*sr) or not np.isfinite(y).all():raise ValueError('invalid model output')
            a=S[:,sl].ravel();x=X[:,sl].ravel();den=float(a@a);stems={}
            for k,z in zip(model.sources,y[:,:,sl].astype(float)):
                z=z.ravel();g=float(z@a/den);r=z-g*a
                stems[k]=dict(target_projection_gain=g,si_sdr_db=db((g*g*den)/max(float(r@r),1e-30)),energy_relative_to_target_db=db(float(z@z)/den))
            row=dict(c)
            row.update(active_metrics=metrics(y[3,:,sl].astype(float).ravel(),a,x),full_metrics=metrics(y[3].astype(float).ravel(),S.ravel(),X.ravel()),active_input_ratio_db=float(20*np.log10(rms(S[:,sl])/rms(B[:,sl]))),reconstruction_relative_rms=float(rms(X-y.sum(0))/rms(X)),elapsed_seconds=time.monotonic()-t,stems=stems,sum_projection_gain=sum(z['target_projection_gain'] for z in stems.values()),target_rms=rms(S),scale=float(scale),finite_outputs=True)
            out['cases'].append(row);save('full_results.json',out);print(json.dumps(row,allow_nan=False),flush=True)
        out.update(execution='complete',active_controls_pass=all(r['active_metrics']['pass'] for r in out['cases']),elapsed_seconds=time.monotonic()-start)
        save('full_results.json',out)
        return 0 if out['active_controls_pass'] else 3
    except Exception as e:
        out.update(execution='failed',error_type=type(e).__name__,error=str(e),elapsed_seconds=time.monotonic()-start)
        save('full_results.json',out)
        raise
if __name__=='__main__':raise SystemExit(main())
