"""Small hand-written retrieval check. TF-IDF is used only as an offline comparator."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from recall.semantic import get_encoder
from recall.synthetic import MISTAKES,generate
QUERIES=[
 'I indexed one slot too far in the list',
 'The last item was never processed',
 'I accessed a position beyond the end of the list',
 'My binary search moved the lower limit incorrectly',
 'My binary search interval stays the same after checking the middle',
 'Binary search keeps looping forever',
 'I forgot to record which nodes I had already explored',
 'I keep revisiting nodes in my graph',
 'I did not track explored nodes during traversal',
 'My DP state transition uses an invalid move',
 'My DP recurrence uses the wrong previous value',
 'I left the first cells of my DP table empty',
 'I left out the simplest case of recursion',
 'My recursive procedure never returns',
 'I used the wrong condition to stop recursing',
 'I explored children of the tree in the wrong sequence',
 'I dereferenced an absent child node',
 'The algorithm skips terminal nodes of a tree']
def main():
    notes=generate(42)[1]
    expected=[s for topic in MISTAKES for s in topic]
    assert len(expected)==len(QUERIES)
    unique=notes.mistake.drop_duplicates().tolist()
    baseline=TfidfVectorizer(ngram_range=(1,2),max_features=384).fit(notes.mistake)
    model=get_encoder()
    lexical=(baseline.transform(QUERIES)@baseline.transform(unique).T).toarray()
    dense=model.transform(QUERIES)@model.transform(unique).T
    results=[]
    for name,sim in [('tfidf',lexical),('minilm',dense)]:
        ranks=[]
        for q,target,s in zip(QUERIES,expected,sim):
            hits=[unique[j] for j in np.argsort(-s,kind='stable') if s[j]>0]
            rank=hits.index(target)+1 if target in hits else 0
            ranks.append(rank)
            results.append(dict(model=name,query=q,expected=target,first=hits[0] if hits else '',rank=rank))
        print(name,'top 1',ranks.count(1),'top 3',sum(0<x<=3 for x in ranks),'of',len(ranks))
    output=Path(__file__).resolve().parent/'outputs'
    output.mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(output/'search_check.csv',index=False)
if __name__=='__main__':
    main()
