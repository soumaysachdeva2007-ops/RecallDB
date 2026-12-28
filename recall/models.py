"""Train and evaluate two probabilistic recall models on chronological data."""
import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score
from .features import FEATURES, HLR_FEATURES

class HalfLifeModel(BaseEstimator):
    """Fit log2(half-life) as a linear function of standardized history features."""
    def fit(self, rows, y):
        self.scaler = StandardScaler().fit(rows[HLR_FEATURES])
        x = self._design(rows)
        t = rows.days_elapsed.to_numpy()
        y = np.asarray(y)
        def loss(w):
            p = self._prob(x,t,w)
            return -np.mean(y*np.log(p)+(1-y)*np.log1p(-p)) + .005*np.sum(w[1:]**2)
        start=np.zeros(x.shape[1]);start[0]=3
        result=minimize(loss,start,method="L-BFGS-B",bounds=[(-5,12)]+[(-4,4)]*(len(start)-1))
        if not result.success:
            raise RuntimeError("HLR optimizer: "+result.message)
        self.weights_=result.x
        return self
    def _design(self,rows):
        return np.column_stack([np.ones(len(rows)),self.scaler.transform(rows[HLR_FEATURES])])
    @staticmethod
    def _prob(x,t,w):
        h=2**np.clip(x@w,-10,20)
        return np.clip(2**(-t/h),1e-7,1-1e-7)
    def predict_proba(self,rows):
        p=self._prob(self._design(rows),rows.days_elapsed.to_numpy(),self.weights_)
        return np.column_stack([1-p,p])

def evaluate(y,p):
    return {"accuracy":float(accuracy_score(y,p>=.5)),"log_loss":float(log_loss(y,p,labels=[0,1])),
            "brier_score":float(brier_score_loss(y,p)),"roc_auc":float(roc_auc_score(y,p))}

def train(samples):
    cutoff=int(samples.day.quantile(.8))
    train_rows=samples[samples.day<cutoff]
    test_rows=samples[samples.day>=cutoff]
    models={
        "logistic_regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(train_rows[FEATURES],train_rows.remembered),
        "half_life_regression":HalfLifeModel().fit(train_rows,train_rows.remembered)
    }
    metrics={"data_origin":"synthetic only","split_day":cutoff,"train_rows":len(train_rows),"test_rows":len(test_rows),
             "test_positive_rate":float(test_rows.remembered.mean()),"models":{}}
    y=test_rows.remembered
    metrics["models"]["constant_baseline"]=evaluate(y,np.full(len(y),train_rows.remembered.mean()))
    for name,model in models.items():
        p=model.predict_proba(test_rows[FEATURES] if name=="logistic_regression" else test_rows)[:,1]
        metrics["models"][name]=evaluate(y,p)
    return models,metrics
