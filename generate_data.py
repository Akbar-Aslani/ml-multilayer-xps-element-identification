"""Generate a fully synthetic, simplified XPS multilayer depth-profile dataset."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = ["O", "Al", "Si", "Ti", "Cr", "Fe", "Ni", "Cu", "Zn"]
LINES = {"O":531.0, "Al":74.5, "Si":103.3, "Ti":458.5, "Cr":576.5,
         "Fe":710.8, "Ni":854.0, "Cu":932.7, "Zn":1021.8}
MATERIALS = {"SiO2":{"Si":1,"O":2}, "TiO2":{"Ti":1,"O":2},
 "Al2O3":{"Al":2,"O":3}, "Fe2O3":{"Fe":2,"O":3}, "NiO":{"Ni":1,"O":1},
 "ZnO":{"Zn":1,"O":1}, "Cr2O3":{"Cr":2,"O":3}, "Cu":{"Cu":1}}

def gaussian(x, mu, sigma):
    return np.exp(-0.5*((x-mu)/sigma)**2)

def main(seed=20261221, n_samples=180):
    rng=np.random.default_rng(seed)
    energy=np.arange(0,1100.1,2.0)
    rows=[]; meta=[]
    comp={}
    for mat, formula in MATERIALS.items():
        total=sum(formula.values())
        comp[mat]={el:formula.get(el,0)/total for el in ELEMENTS}
    for sid in range(n_samples):
        stack=[]
        while len(stack)<3:
            m=rng.choice(list(MATERIALS))
            if not stack or m!=stack[-1]: stack.append(m)
        thickness=rng.uniform(7,15,3); bounds=np.cumsum(thickness)
        depths=np.arange(0.5,bounds[-1],2.0)
        shift=rng.normal(0,0.18); noise=rng.uniform(0.003,0.012)
        sigma=rng.uniform(0.65,1.0)
        sens={e:rng.uniform(0.7,1.3) for e in ELEMENTS}
        for z in depths:
            li=min(int(np.searchsorted(bounds,z,side="right")),2)
            u=np.arange(0,14.1,0.5); w=np.exp(-u/2.5); w/=w.sum()
            signals={e:0.0 for e in ELEMENTS}
            for du,ww in zip(u,w):
                zz=min(z+du,bounds[-1]-1e-6)
                idx=min(int(np.searchsorted(bounds,zz,side="right")),2)
                for e in ELEMENTS: signals[e]+=ww*comp[stack[idx]][e]
            spectrum=np.zeros_like(energy,dtype=float)
            for e,frac in signals.items():
                if frac>0:
                    spectrum += frac*sens[e]*rng.uniform(.85,1.15)*gaussian(
                        energy,LINES[e]+shift+rng.normal(0,.05),sigma)
            spectrum += .008+.000004*energy+rng.uniform(0,.003)
            spectrum=np.clip(spectrum+rng.normal(0,noise,energy.size),0,None)
            row={"sample_id":f"S{sid:03d}","sputter_depth_nm":round(float(z),2),
                 "layer_index":li,"layer_material":stack[li]}
            row.update({f"y_{e}":int(MATERIALS[stack[li]].get(e,0)>0) for e in ELEMENTS})
            row.update({f"be_{v:.0f}":float(x) for v,x in zip(energy,spectrum)})
            rows.append(row)
        meta.append({"sample_id":f"S{sid:03d}","layer_1":stack[0],"layer_2":stack[1],
          "layer_3":stack[2],"thickness_1_nm":round(float(thickness[0]),2),
          "thickness_2_nm":round(float(thickness[1]),2),"thickness_3_nm":round(float(thickness[2]),2)})
    (ROOT/"data").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT/"data/synthetic_xps_depth_profiles.csv.gz",index=False,compression="gzip")
    pd.DataFrame(meta).to_csv(ROOT/"data/synthetic_stack_metadata.csv",index=False)

if __name__=="__main__": main()
