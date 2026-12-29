"""Same numbers, different grouping. Pure Python with explicit float32 / bfloat16 rounding."""
import struct,random,math,json,statistics as st
f32=lambda x: struct.unpack('f',struct.pack('f',x))[0]
def bf(x):
    if x==0: return 0.0
    m,e=math.frexp(x); return math.ldexp(round(m*256),e-8)
def split(v,parts):
    n=len(v)//parts; s=[]
    for i in range(parts):
        a=0.0
        for x in v[i*n:(i+1)*n]: a=f32(a+x)
        s.append(a)
    t=0.0
    for x in s: t=f32(t+x)
    return t
if __name__=="__main__":
    R=random.Random(0); out={}
    # 1) dot products whose terms are identical, summed in 1..64 blocks
    vals=[]; D=[]
    for _ in range(2000):
        v=[f32(R.gauss(0,1)*R.gauss(0,1)) for _ in range(1024)]
        a,b=split(v,1),split(v,16); D.append(a-b)
    print("fp32: identical %.3f"%(sum(d==0 for d in D)/len(D)),"std",st.pstdev(D),"max",max(map(abs,D)))
    v=[f32(R.gauss(0,1)*R.gauss(0,1)) for _ in range(1024)]
    out["one"]=[[p,split(v,p)] for p in (1,2,4,8,16,32,64)]; print("distinct answers for one vector:",len({x[1] for x in out["one"]}),out["one"])
    # 2) mean of n BF16 values accumulated in BF16 vs FP32
    acc=[]
    for n in (8,16,32,64,128,256,512,1024):
        eb=[];ef=[]
        for _ in range(200):
            mu=R.gauss(0,1); w=[bf(mu+R.gauss(0,1)) for _ in range(n)]; ex=math.fsum(w)/n
            s=0.0;q=0.0
            for x in w: s=bf(s+x); q=f32(q+x)
            eb.append(abs(s/n-ex)); ef.append(abs(q/n-ex))
        acc.append([n,st.mean(eb),st.mean(ef)]); print(acc[-1])
    out["acc"]=acc
    # 3) normalise-then-mean vs mean-then-normalise, 256-d, token norms log-normal with spread s
    ang=[]
    for s in (0,.1,.2,.4,.6,.8,1.0):
        a=[]
        for _ in range(60):
            c=[R.gauss(0,1) for _ in range(256)]; T=[]
            for _ in range(32):
                u=[.7*x+R.gauss(0,1) for x in c]; k=math.exp(R.gauss(0,s))/math.sqrt(sum(x*x for x in u)); T.append([x*k for x in u])
            m1=[sum(t[i] for t in T) for i in range(256)]; nn=[math.sqrt(sum(x*x for x in t)) for t in T]
            m2=[sum(t[i]/q for t,q in zip(T,nn)) for i in range(256)]
            a.append(sum(x*y for x,y in zip(m1,m2))/math.sqrt(sum(x*x for x in m1)*sum(x*x for x in m2)))
        ang.append([s,st.mean(a),min(a)]); print("norm spread",s,"cosine mean/min",ang[-1][1:])
    out["cos"]=ang; json.dump(out,open("float_order.json","w"))
