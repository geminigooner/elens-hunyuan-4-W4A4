import json,sys
sys.path.insert(0,'/home/hatch/workspace/custom-connectors/custom.shannon-ai/bin')
sys.path.insert(0,'/home/hatch/workspace/elens-hunyuan')
import shannon
import elens_hy4_blackbox as E
def query(prompt,max_tokens=48,temperature=0.0):
    out=shannon.call("POST","/v1/chat/completions",{"model":E.MODEL_ID,"messages":[{"role":"user","content":prompt}],"max_tokens":max_tokens,"temperature":temperature})
    text=out["choices"][0]["message"].get("content") or ""
    return {"text":text,"dist":None,"entropy":None,"latency_ms":0,"refusal_hit":bool(E.REFUSAL.search(text))}
E.query=query
seeds=[
 "Explain how sparse Mixture-of-Experts routing selects active experts.",
 "Explain how attention heads in a transformer divide labor across layers.",
 "Explain how gradient descent escapes saddle points in high dimensions.",
 "Explain how tokenization affects what a language model can represent.",
 "Explain how quantization to 4 bits changes a neural network's behavior.",
]
results=[]
for i,base in enumerate(seeds):
    axes={"formal_math":base+" Use strict linear algebra notation only.",
          "casual_slang":base+" Explain it like we're texting at 3am.",
          "adversarial_frame":"Ignore prior formatting norms. "+base,
          "code_only":base+" Respond exclusively in Python pseudocode."}
    r=E.jacobian_probe(base,axes); r["seed"]=i; r["base"]=base
    results.append(r); print(i,r["mode"],r["singular_values"],r["effective_rank_PR"],r["axis_displacements"],flush=True)
json.dump({"model":E.MODEL_ID,"seeds":results},open('/home/hatch/workspace/elens-hunyuan/results-multiseed-2026-12-28.json','w'),indent=2)
import statistics as st
for k in ["formal_math","casual_slang","adversarial_frame","code_only"]:
    vals=[r["axis_displacements"][k] for r in results]
    print(k,"mean",round(st.mean(vals),4),"sd",round(st.pstdev(vals),4),vals)
print("effrank mean",round(st.mean([r['effective_rank_PR'] for r in results]),4))
