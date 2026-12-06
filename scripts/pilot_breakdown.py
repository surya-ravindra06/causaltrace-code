import pandas as pd, json
lp=json.load(open("data/labels/LATEST_pilot.json")); df=pd.read_parquet("data/labels/"+lp["file"])
print("n",len(df))
for m in ["T1","T2","T4","T5","T7"]:
    d=df[m].dropna(); s=df["sham_"+m].dropna()
    print("%s: delete mean %+.4f (sig %.1f%%)  sham mean %+.4f (sig %.1f%%)" % (m, d.mean(), 100*(df["p_"+m]<.05).mean(), s.mean(), 100*(df["sham_p_"+m]<.05).mean()))
print("influential delete", df.influential.mean(), "sham", df.sham_influential.mean())
print(df.groupby("cited_in_base")[["T1","T2","T5","T7","influential"]].mean().round(4), df.cited_in_base.value_counts().to_dict())
print(df.groupby("selection_reason")["influential"].agg(["mean","count"]))
print("T2 noise floor mean", df.T2_noise_floor.mean(), "T2_cross", df.T2_cross_mean.mean())
print(df[df.influential][["query_id","site_id","selection_reason","cited_in_base","T1","p_T1","T2","p_T2"]].to_string())
