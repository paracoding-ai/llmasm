import json,struct,subprocess,numpy as np
def rng(repo,shard,name,off,n,hdrf):
    h=json.load(open(hdrf)); hl=None
    u="https://huggingface.co/%s/resolve/main/model-%05d-of-00065.safetensors"%(repo,shard)
    b=subprocess.check_output(["curl","-sL","-r","0-7",u]); hl=struct.unpack("<Q",b)[0]
    a=8+hl+h[name]["data_offsets"][0]+off
    return np.frombuffer(subprocess.check_output(["curl","-sL","-r","%d-%d"%(a,a+n-1),u]),np.uint8)
# BF16 up_proj expert 0: [in 8192][out 4096]; first 32 in-rows
bf=rng("Amazon-FMR/Ergo-bf16",3,"layers.1.feed_forward.up_proj",0,32*4096*2,"bf/hdr00003.json")
W=(bf.view(np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(32,4096)   # W[in,out]
q=rng("amazon-fmr/ergo",3,"layers.1.feed_forward.up_proj",0,16*4096,"hdr00003.json").reshape(16,4096)
s=rng("amazon-fmr/ergo",3,"layers.1.feed_forward.up_proj_scale",0,16*256,"hdr00003.json").reshape(16,256)
LUT=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],np.float32)
blk=q[:,:16]; sc=2.0**(s[:,0].astype(np.float32)-127)
lo=LUT[blk&15]; hi=LUT[blk>>4]
A=np.empty((16,32),np.float32); A[:,0::2]=lo; A[:,1::2]=hi; A*=sc[:,None]   # lo=even
B=np.concatenate([lo,hi],1)*sc[:,None]                                     # lo=first16
ref=W[:32,:16].T   # [out 0..15][in 0..31]
for nm,X in (("lo=even",A),("lo=first16",B)):
    print(nm,"corr %.4f"%np.corrcoef(X.ravel(),ref.ravel())[0,1],"maxerr %.4g"%np.abs(X-ref).max(), "refmax %.4g"%np.abs(ref).max())
