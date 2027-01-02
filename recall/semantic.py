"""MiniLM embeddings for both event retrieval and the static search index."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import onnxruntime as ort
from sklearn.cluster import KMeans
from tokenizers import Tokenizer

ASSETS = Path(__file__).resolve().parents[1] / 'assets' / 'encoder'
MODEL = 'all-MiniLM-L6-v2/quint8/1110a243'
DIM = 384

class Encoder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(ASSETS / 'tokenizer.json'))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=256)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        model = b''.join((ASSETS / f'model.onnx.part{i:02d}').read_bytes() for i in range(3))
        self.session = ort.InferenceSession(model,
            sess_options=opts, providers=['CPUExecutionProvider'])

    def encode(self, text):
        # Single unpadded sentence keeps quantization independent of batch composition.
        ids = np.asarray([self.tokenizer.encode(str(text)).ids],dtype=np.int64)
        tokens = self.session.run(['last_hidden_state'],dict(input_ids=ids,
            attention_mask=np.ones_like(ids),token_type_ids=np.zeros_like(ids)))[0]
        pooled = tokens[0].mean(axis=0)
        return pooled / max(np.linalg.norm(pooled),1e-12)

    def transform(self, texts):
        unique, inverse = np.unique(np.asarray(list(texts),dtype=str),return_inverse=True)
        if not len(unique):
            return np.empty((0,DIM),dtype='float32')
        return np.stack([self.encode(s) for s in unique])[inverse]

@lru_cache(maxsize=1)
def get_encoder():
    return Encoder()

def build_vectors(notes,path):
    encoder = get_encoder()
    matrix = encoder.transform(notes.mistake)
    n = min(6,notes.mistake.nunique())
    if not n:
        raise ValueError('No mistake descriptions to index')
    labels = KMeans(n_clusters=n,random_state=42,n_init=10).fit_predict(matrix)
    with open(path,'wb') as f:
        np.savez_compressed(f,model=MODEL,vectors=matrix,student_ids=notes.student_id.to_numpy(),
            problem_ids=notes.problem_id.to_numpy(),days=notes.day.to_numpy(),
            texts=notes.mistake.to_numpy(dtype=str),clusters=labels)
    return encoder,labels

def retrieve(query,vectorizer,path,k=5,student_id=None):
    """Return up to k distinct descriptions, optionally within one student's records."""
    if not query.strip() or k<=0:
        return []
    with np.load(path,allow_pickle=False) as data:
        if 'model' not in data or str(data['model'])!=MODEL:
            raise ValueError('Old vector index. Run demo.py to rebuild with MiniLM.')
        texts=data['texts']
        ids=np.arange(len(texts))
        if student_id is not None:
            ids=ids[data['student_ids']==student_id]
        _,first=np.unique(texts[ids],return_index=True)
        ids=ids[np.sort(first)]
        if not len(ids):
            return []
        q=vectorizer.encode(query.strip())
        scores=np.clip(data['vectors'][ids]@q,-1,1)
        students,problems=data['student_ids'],data['problem_ids']
        return [dict(mistake=str(texts[ids[j]]),score=float(scores[j]),
                     student_id=int(students[ids[j]]),problem_id=int(problems[ids[j]]))
                for j in np.argsort(-scores,kind='stable')[:k] if scores[j]>0]
