"""Train and evaluate a multi-label element classifier with sample-grouped splitting."""
from pathlib import Path
import json
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report

ROOT=Path(__file__).resolve().parents[1]
ELEMENTS=["O","Al","Si","Ti","Cr","Fe","Ni","Cu","Zn"]

def main():
    df=pd.read_csv(ROOT/"data/synthetic_xps_depth_profiles.csv.gz")
    feature_cols=[c for c in df.columns if c.startswith("be_")]
    target_cols=[f"y_{e}" for e in ELEMENTS]
    X=df[feature_cols].values; Y=df[target_cols].values; groups=df.sample_id.values
    split=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=42)
    tr,te=next(split.split(X,Y,groups))
    model=MultiOutputClassifier(ExtraTreesClassifier(
        n_estimators=140,min_samples_leaf=1,max_features="sqrt",
        class_weight="balanced",n_jobs=-1,random_state=42))
    model.fit(X[tr],Y[tr]); pred=model.predict(X[te])
    report=classification_report(Y[te],pred,target_names=ELEMENTS,
                                 output_dict=True,zero_division=0)
    metrics={"dataset_type":"fully synthetic; not experimental data",
      "n_stacks":int(df.sample_id.nunique()),"n_spectra":int(len(df)),
      "n_train_spectra":int(len(tr)),"n_test_spectra":int(len(te)),
      "split":"GroupShuffleSplit by sample_id; test_size=0.25",
      "micro_f1":float(f1_score(Y[te],pred,average="micro",zero_division=0)),
      "macro_f1":float(f1_score(Y[te],pred,average="macro",zero_division=0)),
      "exact_match_accuracy":float(accuracy_score(Y[te],pred)),
      "per_element_f1":{e:float(report[e]["f1-score"]) for e in ELEMENTS},
      "caveat":"Scores apply only to this simplified synthetic simulator."}
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"results/metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))

if __name__=="__main__": main()
