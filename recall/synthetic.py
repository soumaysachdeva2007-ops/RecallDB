"""Seeded simulated recall events; no real students or measured retention."""
import numpy as np
import pandas as pd

TOPICS = ["Arrays", "Binary Search", "Graphs", "Dynamic Programming", "Recursion", "Trees"]
PROBLEMS = [
    "Two Sum", "Prefix Sum", "Maximum Subarray", "Sliding Window",
    "Lower Bound", "Search Rotated Array", "First Occurrence", "Search Answer",
    "Number of Islands", "Graph BFS", "Shortest Path", "Connected Components",
    "Coin Change", "House Robber", "Knapsack", "Longest Subsequence",
    "Generate Subsets", "Permutations", "Tower of Hanoi", "Combination Sum",
    "Tree Traversal", "Lowest Common Ancestor", "Tree Diameter", "Validate BST",
]
MISTAKES = [
    ["off by one array index", "forgot to include final element", "incorrect array boundary"],
    ["wrong binary search left boundary", "failed to update midpoint range", "binary search termination incorrect"],
    ["forgot to mark visited node", "visited graph vertex twice", "missing visited set in traversal"],
    ["incorrect DP state transition", "wrong recurrence relation", "failed to initialize DP state"],
    ["missing recursion base case", "recursive call never terminates", "forgot termination condition"],
    ["incorrect tree traversal order", "missed null child", "forgot leaf node condition"],
]
COLS = ["student_id","problem_id","topic_id","difficulty","day","solve_minutes","hints","confidence","review_no","remembered"]

def generate(seed=42, students=80):
    rng = np.random.default_rng(seed)
    rows, notes = [], []
    for sid in range(1, students+1):
        aptitude = rng.normal(0, .55, len(TOPICS))
        for pid in rng.choice(len(PROBLEMS), size=12, replace=False):
            pid = int(pid)
            topic = pid // 4
            difficulty = 1 + pid % 3
            day = int(rng.integers(0, 20))
            minutes = int(np.clip(rng.normal(12 + 9*difficulty - 4*aptitude[topic], 6), 5, 80))
            hints = int(np.clip(rng.poisson(max(.2,.65*difficulty-.3*aptitude[topic])),0,5))
            confidence = int(np.clip(round(5-.65*difficulty-.35*hints+aptitude[topic]+rng.normal(0,.6)),1,5))
            rows.append([sid,pid,topic,difficulty,day,minutes,hints,confidence,0,1])
            successes, failures = 0, 0
            for review in range(1,int(rng.integers(4,8))):
                gap = int(rng.integers(1,16))
                day += gap
                # Hidden aptitude and stochastic outcomes keep the simulated task nontrivial.
                log2_half_life = 2.6 + .28*confidence - .28*difficulty - .15*hints + .30*successes - .10*failures + aptitude[topic]
                p = 2 ** (-gap/(2**log2_half_life))
                remembered = int(rng.random() < p)
                rows.append([sid,pid,topic,difficulty,day,minutes,hints,confidence,review,remembered])
                successes += remembered
                failures += 1-remembered
                if not remembered:
                    notes.append({"student_id":sid,"problem_id":pid,"day":day,"mistake":str(rng.choice(MISTAKES[topic]))})
    return pd.DataFrame(rows,columns=COLS).sort_values(["day","student_id","problem_id","review_no"]).reset_index(drop=True),pd.DataFrame(notes,columns=["student_id","problem_id","day","mistake"])
