"""Public-only Whisper Javanese timestamp preflight, not singing ground truth.
Whisper code/weights MIT; FLEURS and VocalSet CC BY 4.0.
Only licensed public recordings; no reference lyrics, private inputs or secrets.
"""
import hashlib, json, re, sys, time, urllib.request, wave, io, subprocess, os
from pathlib import Path
import numpy as np
import torch, whisper
from scipy.signal import resample_poly
from importlib.metadata import version
P=Path("alignment-evidence"); P.mkdir(exist_ok=True)
H="ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e"
URL=f"https://openaipublic.azureedge.net/main/whisper/models/{H}/base.pt"
def save(o): (P/"preflight.json").write_text(json.dumps(o,indent=2,allow_nan=False)+"\n")
def download(url,limit):
    if not url.startswith("https://"): raise ValueError("HTTPS required")
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"FTSJM-public-research/1.0"}),timeout=35) as f:
        if not f.geturl().startswith("https://"):raise ValueError("HTTPS redirect required")
        b=f.read(limit+1)
    if len(b)>limit:raise ValueError("size limit")
    return b
def sha(b):return hashlib.sha256(b).hexdigest()
def norm(s):return re.findall(r"[^\W\d_]+",s.casefold())
def edit(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        e=[i]
        for j,y in enumerate(b,1):e.append(min(e[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=e
    return d[-1]
def main():
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    out={"scope":"bounded public speech and lexical-negative preflight; no Javanese singing accuracy or phone-boundary claim","head":os.environ.get("GITHUB_SHA"),"run_id":os.environ.get("GITHUB_RUN_ID"),"model":"Whisper base multilingual","model_sha256":H,"license":"MIT","language":"jw","settings":{"temperature":0,"beam_size":1,"condition_on_previous_text":False,"word_timestamps":True,"fp16":False},"versions":{k:version(k) for k in ["openai-whisper","torch","tiktoken","numpy","scipy","numba"]},"tests":[],"training_overlap":"unknown"}
    save(out)
    data=download(URL,160*1024*1024)
    if sha(data)!=H:raise ValueError("official weight SHA256 mismatch")
    model_path=P/"base.pt";model_path.write_bytes(data);del data
    out["model_bytes"]=model_path.stat().st_size;save(out)
    # Official digest pinned, default torch restricted loader, no unsafe fallback.
    model=whisper.load_model("base",device="cpu",download_root=str(P))
    if not model.is_multilingual or whisper.tokenizer.LANGUAGES.get("jw")!="javanese":raise ValueError("wrong language/model")
    def run(label,x,expected=None,shift=0):
        start=time.monotonic()
        r=model.transcribe(x.astype(np.float32),language="jw",task="transcribe",temperature=0.,beam_size=1,condition_on_previous_text=False,word_timestamps=True,fp16=False,verbose=None)
        words=[{"word":w["word"],"start":w["start"],"end":w["end"],"probability":w["probability"]} for s in r["segments"] for w in s.get("words",[])]
        row={"case":label,"duration":len(x)/16000,"elapsed":time.monotonic()-start,"text":r["text"],"words":words,"segment_count":len(r["segments"]),"valid_intervals":all(0<=w["start"]<=w["end"]<=len(x)/16000+.02 for w in words)}
        if expected is not None:
            row.update(expected=expected,wer=edit(norm(expected),norm(r["text"]))/max(1,len(norm(expected))),shift_seconds=shift)
        out["tests"].append(row);save(out)
        print(json.dumps(row,ensure_ascii=True),flush=True)
    run("silence",np.zeros(8*16000,np.float32))
    url="https://raw.githubusercontent.com/mblackman/vocalset-vowel-voicebanks/c48ab544e94e9788fec11be52b365026bb4a017c/source/vocalset/m2_long_straight_e.wav"
    data=download(url,1000000)
    if len(data)!=846106 or hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!="568bb40aadb570eb0641968fd1723e8f2fe6a45e":raise ValueError("vowel identity")
    with wave.open(io.BytesIO(data),"rb") as f:
        assert f.getframerate()==44100 and f.getsampwidth()==2 and f.getnchannels()==1
        v=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
    st=(len(v)-8*44100)//2;run("known_sustained_vowel_no_lexical_transcript",resample_poly(v[st:st+8*44100],160,441))
    # Optional bounded real speech comparator. Dataset rows API, not a whole corpus download.
    try:
        endpoint="https://datasets-server.huggingface.co/rows?dataset=google%2Ffleurs&config=jv_id&split=test&offset=0&length=1"
        row=json.loads(download(endpoint,1000000))["rows"][0]["row"]
        expected=row["transcription"]; audio_url=row["audio"][0]["src"]
        data=download(audio_url,4000000)
        out["speech_source"]={"dataset":"google/fleurs","config":"jv_id","split":"test","row_index":0,"id":row.get("id"),"sha256":sha(data),"license":"CC BY 4.0"};save(out)
        x=np.frombuffer(subprocess.check_output(["ffmpeg","-hide_banner","-loglevel","error","-i","pipe:0","-ac","1","-ar","16000","-f","f32le","pipe:1"],input=data),dtype="<f4")
        if len(x)>20*16000 or len(x)<16000:raise ValueError("speech clip duration")
        run("fleurs_javanese_speech",x,expected)
        run("fleurs_javanese_speech_plus_2s_silence",np.pad(x,(32000,0)),expected,2.)
    except Exception as e:
        out["speech_blocker"]={"type":type(e).__name__,"message":str(e).split("?")[0][:200]};save(out)
    out["complete"]=True;save(out)
if __name__=="__main__":main()
