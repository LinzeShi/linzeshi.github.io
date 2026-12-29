"""Toy continuous-batching scheduler. Identical requests, admission checks the prompt only.
Cost model: one step = STEP + PREFILL * prefilled tokens (ms). Latest request is preempted and recomputed."""
import json
STEP, PREFILL, BUDGET = 25.0, 0.25, 2048   # ms, ms/token, prefill tokens per step
def run(cache, n=156, P=2048, O=64, wm=0.0, cap=10**9):
    wait=[[P,0] for _ in range(n)]          # [tokens to prefill, tokens generated]
    live=[]; used=0; t=0.0; pre=0; redo=0; peak=0
    while wait or live:
        # grow running requests by one token each, oldest first
        i=0
        while i<len(live):
            while used+1>cache and i<len(live):
                v=live.pop(); used-=P+v[1]; pre+=1; wait.insert(0,[P+v[1],v[1]])
            if i>=len(live): break
            live[i][1]+=1; used+=1; i+=1
        done=[r for r in live if r[1]>=O]; live=[r for r in live if r[1]<O]; used-=sum(P+r[1] for r in done)
        pf=0
        while wait and len(live)<cap and pf+wait[0][0]<=max(BUDGET,wait[0][0]) and used+wait[0][0]<=cache-(wm*cache if live else 0):
            r=wait.pop(0); pf+=r[0]; used+=r[0]; redo+=r[0] if r[1] else 0; live.append([0,r[1]])
            if pf>=BUDGET: break
        peak=max(peak,len(live)); t+=STEP+PREFILL*pf
    return t/1000,pre,redo,peak
if __name__=="__main__":
    out=[]
    for c in range(8000,40001,128):
        a=run(c); b=run(c,wm=.05); k=run(c,cap=c//(2048+64)); out.append((c,a[0],a[1],a[3],b[0],b[1],k[0],k[1]))
    json.dump(out,open("kv_sawtooth.json","w"))
    for c in (25376,27392,28160,29088): print(c,run(c),"wm5%",run(c,wm=.05),"cap",run(c,cap=c//2112))
    w=[(out[i+1][1]-out[i][1],out[i][0]) for i in range(len(out)-1)]; print("worst +128 tokens:",sorted(w)[-4:])
    print("share of cache sizes with preemption",sum(o[2]>0 for o in out)/len(out), "with wm",sum(o[5]>0 for o in out)/len(out))
