#!/usr/bin/env python3
"""Attribution of logP(yes)-logP(no) to image tokens, 10 development cases. Aggregates only."""
import sys,json,hashlib,importlib.util,glob,collections,time
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoProcessor
name=sys.argv[1]; G=8
R=Path('/raid/trf553/vlm-faithfulness'); O=R/'experiments/faithfulness_v1/v4_36regions'
sp=importlib.util.spec_from_file_location('rv2',R/'phase3/structured_pilot/code/v2_runner/run_v2.py'); B=importlib.util.module_from_spec(sp); sp.loader.exec_module(B)
sys.path.insert(0,'/raid/trf553/vlm-faithfulness/experiments/faithfulness_v1/code'); import models_extra; models_extra.patch(B)
mid,rev,cls,dt,kw,ip=B.MODELS[name]; snap=B.CACHE/('models--'+mid.replace('/','--'))/'snapshots'/rev
recs=json.load(open(O/'dev60_v4.json')); by=collections.defaultdict(list)
for r in recs: by[r['group']].append(r)
sel=by['ms_cxr_annotated'][:5]+by['report_negative_control'][:5]
ann={m['dicom_id']:m for m in json.load(open(glob.glob(str(R/'phase1/run*/manifest.json'))[0]))}
occ=np.load(O/f'occlusion_pilot/{name}_maps.npz')
proc=AutoProcessor.from_pretrained(str(snap),local_files_only=True,**kw); assert type(proc.image_processor).__name__==ip
model=cls.from_pretrained(str(snap),local_files_only=True,torch_dtype=dt,attn_implementation='eager').to('cuda').eval()
for p in model.parameters(): p.requires_grad_(False)
enc=lambda s: proc.tokenizer.encode(s,add_special_tokens=False); pre=enc(B.PREFIX); yes=enc(B.PREFIX+'yes')[-1]; no=enc(B.PREFIX+'no')[-1]
assert len(enc(B.PREFIX+'yes'))==len(pre)+1==len(enc(B.PREFIX+'no'))
itok=getattr(model.config,'image_token_id',None) or getattr(model.config,'image_token_index')
lm=model.model.language_model; cap={}
def hook(m,a,k):
    e=k['inputs_embeds'].detach().requires_grad_(True); cap['e']=e; k['inputs_embeds']=e
    ds=k.get('deepstack_visual_embeds'); cap['d']=[]
    if ds is not None: cap['d']=[x.detach().requires_grad_(True) for x in ds]; k['deepstack_visual_embeds']=cap['d']
    return a,k
lm.register_forward_pre_hook(hook,with_kwargs=True)
def inp(img,prompt):
    m=[{'role':'user','content':[{'type':'image','image':img},{'type':'text','text':prompt}]},{'role':'assistant','content':[{'type':'text','text':B.PREFIX}]}]
    b=proc.apply_chat_template(m,tokenize=True,continue_final_message=True,return_dict=True,return_tensors='pt')
    return {k:v.to('cuda',dtype=dt if v.is_floating_point() else v.dtype) for k,v in b.items()}
def shape(b,n):
    if 'image_grid_thw' in b: _,h,w=b['image_grid_thw'][0].tolist(); h//=2; w//=2
    else: h=w=int(round(n**.5))
    assert h*w==n,(h,w,n); return h,w
def W(n):  # area-overlap weights, n bins -> G bins (average)
    a=np.zeros((G,n))
    for i in range(G):
        lo,hi=i*n/G,(i+1)*n/G
        for j in range(n): a[i,j]=max(0,min(hi,j+1)-max(lo,j))
    return a/a.sum(1,keepdims=True)
def togrid(v,hw): h,w=hw; return W(h)@v.reshape(h,w)@W(w).T
def maps(img,prompt):
    b=inp(img,prompt); pos=(b['input_ids'][0]==itok).nonzero()[:,0]; hw=shape(b,len(pos))
    with torch.enable_grad():
        out=model(**b,output_attentions=True,use_cache=False)
        lp=out.logits[0,-1].float().log_softmax(-1); s=lp[yes]-lp[no]
        gr=torch.autograd.grad(s,[cap['e']]+cap['d']+list(out.attentions))
    nd=len(cap['d']); ge,gd,ga=gr[0],gr[1:1+nd],gr[1+nd:]; n=b['input_ids'].shape[1]; I=torch.eye(n,device='cuda')
    ro=I.clone(); gw=I.clone()
    for A,dA in zip(out.attentions,ga):
        a=A[0].detach().float(); m=a.mean(0)+I; ro=(m/m.sum(-1,keepdim=True))@ro
        c=(a*dA[0].float()).clamp(min=0).mean(0); gw=gw+c@gw
    ixg=(cap['e'].detach().float()[0,pos]*ge.float()[0,pos]).sum(-1)
    for dv,dg in zip(cap['d'],gd): ixg=ixg+(dv.detach().float()*dg.float()).sum(-1)
    M={'rollout':ro[-1,pos],'gradroll':gw[-1,pos],'ixg':ixg}
    M={k:togrid(v.double().cpu().numpy(),hw) for k,v in M.items()}; M['ixg_pos']=np.clip(M['ixg'],0,None)
    assert all(np.isfinite(v).all() for v in M.values())
    return M,float(s),int(lp.argmax()),cap['e'].detach()[0,pos].float().cpu().numpy(),hw
def rank(a): return np.argsort(np.argsort(np.asarray(a).ravel())).astype(float)
def rho(a,b): return float(np.corrcoef(rank(a),rank(b))[0,1]) if np.std(a)>0 and np.std(b)>0 else np.nan
K=['rollout','gradroll','ixg_pos']; res=[];store={};F=['Edema','Pneumothorax','Cardiomegaly','Atelectasis']
al=[0,0];imgs=[]
for n,r in enumerate(sel):
    path=R/'data/mimic-cxr-jpg'/r['image_path']; assert hashlib.sha256(path.read_bytes()).hexdigest()==r['image_sha256']
    img=Image.open(path).convert('RGB'); imgs.append(img); w,h=img.size
    M,s,top,E0,hw=maps(img,r['prompt_v4']); M2,s2,*_=maps(img,r['prompt_v4'])
    oth=next(f for f in F if f!=r['finding']); pq=r['prompt_v4'].replace('Is '+r['finding']+' present','Is '+oth+' present'); assert pq!=r['prompt_v4']
    Mq,*_=maps(img,pq)
    if n<3:  # alignment: disturb one grid cell, find which token cell changes most
        for (ci,cj) in ((1,1),(1,6),(6,2),(5,5)):
            a=np.array(img); ys=slice(ci*h//G,(ci+1)*h//G); xs=slice(cj*w//G,(cj+1)*w//G); a[ys,xs]=np.random.default_rng(1).integers(0,255,a[ys,xs].shape,dtype=np.uint8)
            _,_,_,E1,_=maps(Image.fromarray(a),r['prompt_v4']); d=togrid(np.linalg.norm(E1-E0,axis=-1),hw); al[1]+=1; al[0]+=tuple(np.unravel_index(d.argmax(),d.shape))==(ci,cj)
    sv=json.load(open(O/f"dev60_runs/{name}/{r['dicom_id']}.json")); D=occ[f'mean_{n}']; Db=occ[f'blur_{n}']
    x=dict(yes=s>0,match=top==sv['generated_token_ids'][0])
    x['rep']={k:float(np.abs(M[k]-M2[k]).max()) for k in K}
    x['q']={k:rho(M[k],Mq[k]) for k in K}; x['occ']={k:rho(M[k],D) for k in K}; x['occb']={k:rho(M[k],Db) for k in K}; x['occabs']={k:rho(M[k],np.abs(D)) for k in K}
    if r['group']=='ms_cxr_annotated' and s>0:
        T=np.zeros((h,w),bool)
        for q in ann[r['dicom_id']]['annotations']:
            if q['category']==r['finding']: x0,y0,x1,y1=q['box_xyxy_normalized']; T[int(y0*h):int(y1*h),int(x0*w):int(x1*w)]=True
        mg=np.array([[T[i*h//G:(i+1)*h//G,j*w//G:(j+1)*w//G].mean() for j in range(G)] for i in range(G)])
        x['enr']={k:float((M[k]*mg).sum()/M[k].sum()/mg.mean()) for k in K if M[k].sum()>0}
    res.append(x)
    for k in M: store[f'{k}_{n}']=M[k].astype('f4')
    if n==0: print('tokens',hw,flush=True)
cross={k:float(np.mean([rho(store[f'{k}_{i}'],store[f'{k}_{j}']) for i in range(10) for j in range(i)])) for k in K}
occ_null={k:float(np.mean([rho(store[f'{k}_{i}'],occ[f'mean_{j}']) for i in range(10) for j in range(10) if i!=j])) for k in K}
edge={k:float(np.mean([store[f'{k}_{i}'][np.r_[0,7]].sum()+store[f'{k}_{i}'][1:7][:,np.r_[0,7]].sum() for i in range(10)]/np.array([store[f'{k}_{i}'].sum() for i in range(10)]))) for k in K}
# weight randomization: shuffle entries of every matrix in the top half of the language layers
L=lm.layers; g=torch.Generator(device='cuda').manual_seed(5243)
for ly in L[len(L)//2:]:
    for p in ly.parameters():
        if p.dim()==2: p.data=p.data.flatten()[torch.randperm(p.numel(),generator=g,device='cuda')].view_as(p.data)
rz={k:[] for k in K}
for n,r in enumerate(sel):
    try:
        Mr,*_=maps(imgs[n],r['prompt_v4'])
        for k in K: rz[k].append(rho(store[f'{k}_{n}'],Mr[k]))
    except AssertionError: pass
np.savez_compressed(O/f'attribution_pilot/{name}_maps.npz',**store)
f=lambda key,k:[round(float(v),2) for v in np.nanquantile([x[key][k] for x in res],[0,.5,1])]
A=dict(model=name,yes=sum(x['yes'] for x in res),argmax_match=sum(x['match'] for x in res),alignment=f'{al[0]}/{al[1]}')
for k in K: A[k]=dict(repeat_max=max(x['rep'][k] for x in res),same_img_diff_question=f('q',k),cross_image_mean=round(cross[k],2),vs_occ_gray=f('occ',k),vs_occ_blur=f('occb',k),vs_occ_abs=f('occabs',k),vs_OTHER_case_occ=round(occ_null[k],2),edge_share_uniform_is_0p44=round(edge[k],2),randomized_weights=([round(float(v),2) for v in np.nanquantile(rz[k],[0,.5,1])] if rz[k] else 'nonfinite'),box_enrich=[round(x['enr'][k],2) for x in res if 'enr' in x and k in x['enr']])
json.dump(A,open(O/f'attribution_pilot/{name}_summary.json','w'),indent=1,default=float); print(json.dumps(A,default=float))
