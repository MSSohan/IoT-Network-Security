import numpy as np,pandas as pd
r=np.random.default_rng(0); rows=[]
for d in range(6):
  atk = d==5
  for i in range(200):
    row={f"f{j}":abs(r.normal(d*3+j,1)) for j in range(6)}
    row.update(win_start=i*5,device_mac=f"m{min(d,4) if atk else d}",device_name=f"d{d}",source_file=f"s{d}",is_attack_capture=int(atk),capture_date="x",split="train" if i<120 else "val" if i<160 else "test",is_holdout_device=int(d==4),use_for_id=int(not atk))
    rows.append(row)
pd.DataFrame(rows).to_csv("d.csv",index=False)
