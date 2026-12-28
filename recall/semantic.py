"""Small offline lexical baseline, not MiniLM. Separate vector file and exact cosine."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

def build_vectors(notes,path):
    vectorizer=TfidfVectorizer(ngram_range=(1,2),max_features=384)
    matrix=vectorizer.fit_transform(notes.mistake).toarray().astype("float32")
    labels=KMeans(n_clusters=6,random_state=42,n_init=10).fit_predict(matrix)
    # np.savez to a file handle keeps the .vdb extension. This is NPZ, not custom C++ paging.
    with open(path,"wb") as f:
        np.savez_compressed(f,vectors=matrix,student_ids=notes.student_id.to_numpy(),problem_ids=notes.problem_id.to_numpy(),days=notes.day.to_numpy(),texts=notes.mistake.to_numpy(dtype=str),clusters=labels)
    return vectorizer,labels

def retrieve(query,vectorizer,path,k=5,student_id=None):
    with np.load(path,allow_pickle=False) as data:
        q=vectorizer.transform([query]).toarray()[0]
        scores=data["vectors"]@q # TF-IDF rows and query are L2-normalized
        ids=np.flatnonzero(data["student_ids"]==student_id) if student_id is not None else np.arange(len(scores))
        indices=ids[np.argsort(-scores[ids],kind="stable")[:k]]
        return [{"mistake":str(data["texts"][i]),"score":float(scores[i]),"student_id":int(data["student_ids"][i]),"problem_id":int(data["problem_ids"][i])} for i in indices if scores[i]>0]
