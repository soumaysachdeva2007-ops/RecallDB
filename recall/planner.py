from .features import FEATURES
from .synthetic import TOPICS,PROBLEMS

def make_plan(candidates,models,student_id,budget):
    if budget < 0: raise ValueError("Budget must be nonnegative")
    rows=candidates[candidates.student_id==student_id].copy()
    if rows.empty: return []
    rows["logistic_recall"]=models["logistic_regression"].predict_proba(rows[FEATURES])[:,1]
    rows["hlr_recall"]=models["half_life_regression"].predict_proba(rows)[:,1]
    # HLR supplies the scheduling probability; logistic remains a comparison model.
    rows["minutes"]=(rows.solve_minutes*.5).round().clip(5,30).astype(int)
    rows["risk"]=1-rows.hlr_recall
    rows["priority"]=rows.risk*(2-rows.topic_mastery)/rows.minutes
    result=[]
    remaining=budget
    for r in rows.sort_values(["priority","problem_id"],ascending=[False,True]).itertuples():
        if r.minutes<=remaining:
            result.append({"problem":PROBLEMS[r.problem_id],"topic":TOPICS[r.topic_id],"minutes":int(r.minutes),
                           "hlr_recall":round(float(r.hlr_recall),4),"logistic_recall":round(float(r.logistic_recall),4),
                           "topic_mastery":round(float(r.topic_mastery),4),"priority":round(float(r.priority),5),
                           "sm2_due_day":int(r.sm2_due)})
            remaining-=r.minutes
    return result
