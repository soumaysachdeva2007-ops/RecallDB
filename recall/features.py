"""Features at prediction time: never use the outcome being predicted."""
import pandas as pd

FEATURES = ["difficulty","solve_minutes","hints","confidence","days_elapsed","previous_successes","previous_failures","topic_mastery"]
HLR_FEATURES = ["difficulty","solve_minutes","hints","confidence","previous_successes","previous_failures","topic_mastery"]

def make_features(events, as_of=None):
    events = events.sort_values(["day","student_id","problem_id","review_no"])
    if as_of is not None:
        events = events[events.day <= as_of]
    items, topics, samples = {}, {}, []
    # Equal-day outcomes are not allowed to affect each other's topic features.
    for day, group in events.groupby("day", sort=True):
        pending = []
        for r in group.itertuples(index=False):
            key = (r.student_id,r.problem_id)
            tk = (r.student_id,r.topic_id)
            s,f = topics.get(tk,(0,0))
            mastery = (s+1)/(s+f+2)
            if r.review_no == 0:
                items[key] = dict(difficulty=r.difficulty,solve_minutes=r.solve_minutes,hints=r.hints,confidence=r.confidence,
                                  previous_successes=0,previous_failures=0,last_day=day,topic_id=r.topic_id,
                                  repetitions=0,interval=0,ease=2.5)
                continue
            state = items[key]
            samples.append(dict(student_id=r.student_id,problem_id=r.problem_id,day=day,
                **{k:state[k] for k in FEATURES if k not in ("days_elapsed","topic_mastery")},
                days_elapsed=day-state["last_day"],topic_mastery=mastery,remembered=r.remembered))
            state["previous_successes"] += r.remembered
            state["previous_failures"] += 1-r.remembered
            state["last_day"] = day
            # SM-2 consumes a 0-5 grade; binary simulation maps success to 4, failure to 2.
            q = 4 if r.remembered else 2
            if q < 3:
                state["repetitions"],state["interval"] = 0,1
            else:
                n=state["repetitions"]
                state["interval"]=1 if n==0 else 6 if n==1 else max(1,round(state["interval"]*state["ease"]))
                state["repetitions"] += 1
            state["ease"]=max(1.3,state["ease"]+.1-(5-q)*(.08+(5-q)*.02))
            pending.append((tk,r.remembered))
        for tk,outcome in pending:
            s,f=topics.get(tk,(0,0));topics[tk]=(s+outcome,f+1-outcome)
    candidates=[]
    if as_of is not None:
        for (sid,pid),state in items.items():
            s,f=topics.get((sid,state["topic_id"]),(0,0))
            candidates.append(dict(student_id=sid,problem_id=pid,topic_id=state["topic_id"],
                **{k:state[k] for k in FEATURES if k not in ("days_elapsed","topic_mastery")},
                days_elapsed=as_of-state["last_day"],topic_mastery=(s+1)/(s+f+2),
                sm2_due=state["last_day"]+state["interval"]))
    return pd.DataFrame(samples),pd.DataFrame(candidates)
