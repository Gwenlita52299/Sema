import pickle,sys,numpy as np,torch
def d(a,b,p=''):
    if isinstance(a,torch.Tensor): a,b=a.numpy(),b.numpy()
    if isinstance(a,dict):
        if set(a)!=set(b): yield p,'keys',sorted(set(a)^set(b))
        for k in a:
            if k in b: yield from d(a[k],b[k],p+'/'+str(k))
    elif isinstance(a,(list,tuple)):
        if len(a)!=len(b): yield p,'len',(len(a),len(b))
        for i,(x,y) in enumerate(zip(a,b)): yield from d(x,y,f'{p}/{i}')
    elif isinstance(a,np.ndarray):
        if a.shape!=b.shape or not np.array_equal(a,b): yield p,a.shape,b.shape
    elif a!=b and not (a!=a and b!=b): yield p,str(a)[:80],str(b)[:80]
S='/tmp/claude-0/s/327046145107/scratchpad/'
for j in sys.argv[1:]:
    a,b=(pickle.load(open(f'{S}bc_{w}_{j}.pkl','rb')) for w in 'pf'); r=list(d(a,b)); print(j,'differences',len(r),r[:30])
