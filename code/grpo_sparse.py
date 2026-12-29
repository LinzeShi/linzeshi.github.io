"""One yes/no behaviour with probability p = sigmoid(theta). Reward 1 if it appears. GRPO-style normalised advantages.
'Supplied' forces k of the 8 rollouts to show the behaviour. We always report the policy's own p."""
import math,random,json,statistics as st
def sig(x): return 1/(1+math.exp(-x))
def train(p0,G=8,k=0,groups=8,lr=.2,steps=3000,seed=0,pen=0.0):
    R=random.Random(seed); th=math.log(p0/(1-p0)); hist=[p0]; first=None; useful=0
    for s in range(steps):
        p=sig(th); g=0
        for _ in range(groups):
            y=[1]*k+[1 if R.random()<p else 0 for _ in range(G-k)]
            r=[v-(1-v)*pen for v in y]; m=sum(r)/G; sd=math.sqrt(sum((x-m)**2 for x in r)/G)
            if sd==0: continue
            useful+=1; g+=sum((x-m)/sd*(v-p) for x,v in zip(r,y))/G
        th+=lr*g/groups; hist.append(sig(th))
        if first is None and hist[-1]>.5: first=s+1
    return first,useful/(groups*steps),hist
if __name__=="__main__":
    res={}
    for p0 in (.1,.03,.01,.003,.001,.0003):
        row=[p0]
        for k in (0,4):
            f=[train(p0,k=k,seed=s,steps=20000 if k==0 else 400)[0] for s in range(15)]
            row.append(st.median([x if x else 10**9 for x in f]))
        print(row, "groups with signal at start %.4f"%(1-(1-p0)**8)); res[p0]=row[1:]
    pen=[train(.001,seed=3,steps=400,pen=x)[2][-1] for x in (0,1,10)]; print("penalty 0/1/10 same path:",pen)
    json.dump({"steps":res,"h0":[train(.001,seed=s,steps=3000)[2][::10] for s in range(5)],"h4":[train(.001,k=4,seed=s,steps=300)[2] for s in range(5)]},open("grpo_sparse.json","w"))
