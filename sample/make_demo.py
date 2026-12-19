"""Fully synthetic reproducible local demo. NEVER copy private organiser data into the source zip."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
rng=np.random.default_rng(2026)
students=[f"DEMO-S{i:04d}" for i in range(1,241)]
ability={st:float(rng.normal(7.2,1.0)) for st in students}
rows=[];ground_truth={}
# Weight scheme (CC/KTTX/Thi) changes like in the real data: 10/20/70 before semester 2 of 2021-22,
# 10/40/50 from then on. HP is always computed from the row's own scheme.
def scheme(year,sem):return (.1,.2,.7) if (year,sem)<(2021,2) else (.1,.4,.5)
# Injected anomalies (all year >= 2022). kind: exam / continuous = shifted through that component
# and HP recomputed (the formula still holds); hp_direct = added to HP only (off the formula);
# compression = HP squeezed into a narrow band.
INJECT={"D221021":("exam",2.5),"D231071":("exam",2.5),"D241031":("continuous",4.0),
        "D231041":("hp_direct",2.0),"D232062":("hp_direct",-2.0),"D242051":("compression",0.0)}
for year in range(2019,2025):
  for sem in (1,2):
    for courseid in range(1,9):
      course=f"DEMO-M{courseid:03d}"
      grp="N1" if courseid<=4 else "N2"
      ep="Có" if courseid==8 else "Không"
      diff=(-.6 if courseid in (2,7) else .3 if courseid in (1,6) else 0)
      for part in (1,2):
        sec=f"D{year%100:02d}{sem}{courseid:02d}{part}"
        chosen=rng.choice(students,size=30,replace=False)
        kind,effect=INJECT.get(sec,(None,0.0))
        compression=kind=="compression"
        if kind:ground_truth[sec]={"kind":kind,"effect":effect,"compression":compression,
            "weight_scheme":"/".join(str(round(100*w)) for w in scheme(year,sem))}
        wa,wc,we=scheme(year,sem)
        for st in chosen:
          basic=float(np.clip(ability[st]+diff+rng.normal(0,1.05),0,10))
          test=float(np.clip(basic+rng.normal(-.25,.55),0,10))
          cont=float(np.clip(basic+rng.normal(.8,.5),0,10))
          attend=float(np.clip(9+rng.normal(0,.7),0,10))
          if kind=="exam":test=float(np.clip(test+effect,0,10))
          if kind=="continuous":cont=float(np.clip(cont+effect,0,10))
          score=wa*round(attend,1)+wc*round(cont,1)+we*round(test,1)
          score=float(np.clip(score+(effect if kind=="hp_direct" else 0.0),0,10))
          if compression:score=float(np.clip(8.95+rng.normal(0,.15),0,10))
          score=round(score,1)
          rows.append({"Năm học":f"{year}-{year+1}","Học kỳ":sem,"Mã môn":course,"Nhóm môn":grp,
           "Số TC":3,"Là đồ án/thực tập/khóa luận":"Không","Lớp mang mã EP":ep,
           "Mã lớp học phần":sec,"Sĩ số lớp (trong dữ liệu)":30,"Mã SV":st,"Khóa SV":f"K{year-2019+60}",
           "Khoa của SV":"DEMO-KH01","CC":round(attend,1),"KTTX1":round(cont,1),"KTTX2":np.nan,
           "KTTX (TB)":round(cont,1),"Thi":round(test,1),"Điểm HP (thang 10)":score,
           "Cơ cấu trọng số suy ra (CC/KTTX/Thi, %)":"/".join(str(round(100*w)) for w in (wa,wc,we))})
root=Path(__file__).parent
pd.DataFrame(rows).to_csv(root/"demo_synthetic.csv",index=False,encoding="utf-8-sig")
(root/"demo_truth.json").write_text(json.dumps(ground_truth,ensure_ascii=False,indent=2),encoding="utf-8")
print('Synthetic rows:',len(rows),'sections',len(set(r['Mã lớp học phần'] for r in rows)),'injected',ground_truth)
