import numpy as np, pandas as pd
rng=np.random.default_rng(7)
n=60
gio=np.round(rng.uniform(0.5,9,n),1); vang=rng.integers(0,6,n)
diem=np.clip(2.0+0.85*gio-0.35*vang+rng.normal(0,0.7,n),0,10).round(1)
pd.DataFrame({"gio_hoc":gio,"so_buoi_vang":vang,"diem":diem,"dau":(diem>=5).astype(int)}).to_csv("data/diem_thi.csv",index=False)
cen=[(25,20),(55,50),(85,80)]; rows=[]
for (a,b),m in zip([(30,75),(60,50),(90,25)],[50,60,40]):
    for _ in range(m): rows.append((round(float(rng.normal(a,6)),1),int(np.clip(rng.normal(b,9),1,100))))
rng.shuffle(rows)
pd.DataFrame(rows,columns=["thu_nhap","diem_chi_tieu"]).to_csv("data/khach_hang.csv",index=False)
from sklearn.datasets import load_iris
d=load_iris(as_frame=True); df=d.frame.copy(); df.columns=["dai_dai","rong_dai","dai_canh","rong_canh","nhan"]
df["ten_loai"]=df["nhan"].map(dict(enumerate(d.target_names))); df.to_csv("data/iris.csv",index=False)
