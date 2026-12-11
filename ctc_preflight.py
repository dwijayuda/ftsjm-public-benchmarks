"""Bounded public Javanese CTC acquisition/round-trip preflight.
Model by johaness14 (MIT-labelled); OpenSLR41 data CC BY-SA 4.0,
Google and Universitas Gadjah Mada; Sodimana et al., SLTU 2018.
No private audio, text, secrets, training or paid runners.
"""
import hashlib,io,json,os,re,subprocess,time,urllib.request,wave
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample_poly
from huggingface_hub import HfApi,hf_hub_download
from safetensors.torch import save_file,load_file
from transformers import Wav2Vec2ForCTC
from importlib.metadata import version
P=Path('ctc-evidence');P.mkdir(exist_ok=True)
B=P/'compact';B.mkdir(exist_ok=True)
ID='johaness14/wav2vec2-jv-base-openslr'
REV='34adf10'
def digest(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def save(o):(P/'preflight.json').write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
def get(u,limit):
    if not u.startswith('https://'):raise ValueError('HTTPS')
    with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'FTSJM-public-research/1.0'}),timeout=35) as f:
        if not f.geturl().startswith('https://'):raise ValueError('redirect')
        d=f.read(limit+1)
    if len(d)>limit:raise ValueError('size bound')
    return d
def norm(x):
    x=x.astype(np.float32)
    return (x-x.mean())/np.sqrt(x.var()+1e-7)
def main():
    torch.set_num_threads(3);torch.set_num_interop_threads(1);torch.manual_seed(0)
    out={'scope':'Javanese speech CTC candidate generator, compact storage rounding check and lexical negative controls; not singing alignment ground truth','head':os.environ.get('GITHUB_SHA'),'run_id':os.environ.get('GITHUB_RUN_ID'),'model_repo':ID,'requested_revision':REV,'license':'MIT as published by model author; OpenSLR41 source data CC BY-SA 4.0','source_data':'https://www.openslr.org/41/','versions':{k:version(k) for k in ['torch','transformers','huggingface-hub','safetensors','numpy','scipy','tokenizers']},'tests':[],'files':{}}
    save(out)
    info=HfApi().model_info(ID,revision=REV,files_metadata=True,token=False)
    if not info.sha.startswith(REV):raise ValueError('revision')
    out['revision']=info.sha;save(out)
    meta={x.rfilename:x for x in info.siblings}
    source=Path('/tmp/ctc-original');source.mkdir(exist_ok=True)
    allowed=['config.json','preprocessor_config.json','vocab.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','README.md','model.safetensors']
    for name in allowed:
        if name not in meta:
            if name in ['config.json','preprocessor_config.json','vocab.json','model.safetensors','README.md']:raise ValueError('missing '+name)
            continue
        m=meta[name]; p=Path(hf_hub_download(ID,name,revision=info.sha,token=False,local_dir=source))
        h=digest(p); lfs=m.lfs; expected=lfs.sha256 if lfs else None
        if m.size is not None and p.stat().st_size!=m.size:raise ValueError('file size')
        if name=='model.safetensors' and (not expected or h!=expected):raise ValueError('original LFS digest')
        if expected and h!=expected:raise ValueError('LFS digest')
        out['files'][name]={'sha256':h,'lfs_sha256':expected,'bytes':p.stat().st_size,'blob':m.blob_id}
        if name!='model.safetensors':(B/name).write_bytes(p.read_bytes())
        save(out)
    model,li=Wav2Vec2ForCTC.from_pretrained(source,local_files_only=True,use_safetensors=True,trust_remote_code=False,output_loading_info=True)
    if any(li.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']):raise ValueError('incomplete load '+str(li))
    model=model.cpu().float().eval()
    cfg=model.config; vocab=json.loads((B/'vocab.json').read_text()); blank=cfg.pad_token_id
    if blank is None or max(vocab.values())>=cfg.vocab_size:raise ValueError('vocab/blank')
    inverse={v:k for k,v in vocab.items()}
    out['model_config']={'vocab_size':cfg.vocab_size,'blank_id':blank,'conv_stride':list(cfg.conv_stride),'conv_kernel':list(cfg.conv_kernel),'normalization':json.loads((B/'preprocessor_config.json').read_text()),'vocab_tokens':len(vocab)}
    save(out)
    inputs=[('silence',np.zeros(8*16000,np.float32))]
    data=get('https://raw.githubusercontent.com/mblackman/vocalset-vowel-voicebanks/c48ab544e94e9788fec11be52b365026bb4a017c/source/vocalset/m2_long_straight_e.wav',1000000)
    if len(data)!=846106 or hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()!='568bb40aadb570eb0641968fd1723e8f2fe6a45e':raise ValueError('public vowel identity')
    with wave.open(io.BytesIO(data),'rb') as f:
        assert f.getframerate()==44100 and f.getsampwidth()==2 and f.getnchannels()==1
        v=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype(np.float32)/32768
    st=(len(v)-8*44100)//2;inputs.append(('sustained_vowel_no_lexical_transcript',resample_poly(v[st:st+8*44100],160,441)))
    try:
        row=json.loads(get('https://datasets-server.huggingface.co/first-rows?dataset=google%2Ffleurs&config=jv_id&split=test',10000000))['rows'][0]['row']
        speech=get(row['audio'][0]['src'],4000000)
        x=np.frombuffer(subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i','pipe:0','-ac','1','-ar','16000','-f','f32le','pipe:1'],input=speech),dtype='<f4')
        if not 16000<=len(x)<=20*16000:raise ValueError('speech length')
        inputs.append(('fleurs_javanese_speech',x))
        out['speech_source']={'dataset':'google/fleurs','config':'jv_id','split':'test','row_index':0,'id':row.get('id'),'sha256':hashlib.sha256(speech).hexdigest(),'expected':row['transcription'],'license':'CC BY 4.0'}
    except Exception as e:out['speech_blocker']={'type':type(e).__name__,'message':str(e).split('?')[0][:200]}
    save(out)
    def infer(x):
        with torch.inference_mode():return model(torch.from_numpy(norm(x)[None,:])).logits[0].cpu().numpy()
    def decode(a):
        ids=a.argmax(-1).tolist();prev=None;res=[]
        for i in ids:
            if i!=prev and i!=blank:res.append(inverse.get(i,'?'))
            prev=i
        return ''.join(res).replace('|',' ').strip()
    before=[infer(x) for _,x in inputs]
    compact={k:(v.detach().cpu().to(torch.float16) if v.dtype==torch.float32 else v.detach().cpu()).contiguous() for k,v in model.state_dict().items()}
    save_file(compact,str(B/'model.safetensors'),metadata={'format':'pt','source':ID,'revision':info.sha,'transform':'float32 rounded to float16 storage; CPU inference float32'})
    del compact
    state=load_file(B/'model.safetensors',device='cpu');model.load_state_dict(state,strict=True);del state
    out['compact']={'bytes':(B/'model.safetensors').stat().st_size,'sha256':digest(B/'model.safetensors'),'transformation':'float16 storage rounded, copied into float32 model; not original source weights','inference_dtype':'float32'}
    if out['compact']['bytes']>200000000:raise ValueError('compact transfer budget')
    save(out)
    for (label,x),a in zip(inputs,before):
        b=infer(x)
        if not (np.isfinite(a).all() and np.isfinite(b).all() and a.shape==b.shape):raise ValueError('invalid logits')
        r={'case':label,'duration':len(x)/16000,'frames':len(a),'argmax_agreement':float(np.mean(a.argmax(-1)==b.argmax(-1))),'max_abs_logit_delta':float(np.max(abs(a-b))),'source_decode':decode(a),'compact_decode':decode(b)}
        out['tests'].append(r);print(json.dumps(r,ensure_ascii=True),flush=True);save(out)
    out['complete']=True;save(out)
if __name__=='__main__':main()
