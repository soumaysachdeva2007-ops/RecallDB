"""End-to-end reproducible demonstration. Run from any directory."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
from recall.synthetic import generate
from recall.database import Database
from recall.features import make_features
from recall.models import train
from recall.semantic import build_vectors,retrieve
from recall.planner import make_plan

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--student",type=int,default=1)
    parser.add_argument("--budget",type=int,default=45)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if not 1<=args.student<=80 or args.budget<0: parser.error("student must be 1-80 and budget nonnegative")
    data=ROOT/"data";out=ROOT/"outputs"
    for folder in (data,out): folder.mkdir(exist_ok=True)
    events,notes=generate(args.seed)
    events.to_csv(data/"synthetic_events.csv",index=False)
    notes.to_csv(data/"synthetic_mistakes.csv",index=False)
    stored=Database(data/"attempts.rdb").import_csv(data/"synthetic_events.csv")
    print(f"Stored {stored} records in 4 KB Python database pages")
    reopened=Database(data/"attempts.rdb")
    exported=reopened.export_csv(data/"retrieved_events.csv")
    print(f"Read {exported} persisted records")
    loaded=pd.read_csv(data/"retrieved_events.csv")
    pd.testing.assert_frame_equal(events,loaded,check_dtype=False)
    samples,_=make_features(loaded)
    samples.to_csv(data/"training_features.csv",index=False)
    models,metrics=train(samples)
    joblib.dump(models,out/"models.joblib")
    (out/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    as_of=int(loaded.day.max())+7
    _,candidates=make_features(loaded,as_of)
    plan=make_plan(candidates,models,args.student,args.budget)
    vectorizer,labels=build_vectors(notes,data/"vectors.vdb")
    joblib.dump(vectorizer,out/"tfidf.joblib")
    notes.assign(cluster=labels).to_csv(out/"mistake_clusters.csv",index=False)
    matches=retrieve("incorrect DP recurrence transition",vectorizer,data/"vectors.vdb",5)
    report={"data_origin":"synthetic only","seed":args.seed,"students":int(loaded.student_id.nunique()),
            "records":len(loaded),"recall_tests":len(samples),"mistake_notes":len(notes),"as_of_day":as_of,
            "student":args.student,"budget":args.budget,"scheduled_minutes":sum(r["minutes"] for r in plan),
            "revision_plan":plan,"example_global_mistake_search":matches}
    (out/"demo_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("\nSYNTHETIC RESULTS (not real student performance)")
    print(json.dumps(metrics,indent=2))
    print(f"\nStudent {args.student}: revision plan ({args.budget} min)")
    for r in plan:
        print(f"{r['problem']:25} {r['minutes']:2} min | HLR recall {r['hlr_recall']:.1%}")
    print(f"Total: {report['scheduled_minutes']} min")
    print("Results saved in outputs/ and data/.")

if __name__=="__main__":
    main()
