"""Feature engineering and inference matching the research notebook."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array
from sklearn.metrics.pairwise import rbf_kernel, laplacian_kernel, polynomial_kernel
from sklearn.model_selection import train_test_split
RANDOM_STATE = 42
LAB = ['WBC','RBC','HGB','MCV','PCV','PLT']
AGE = 'Umur Total (Bulan)'
FEATURES = ['RBC','HGB','MCV','PCV','MCH','MCHC','Mentzer','logPLT','logWBC','logUmur','JK','G_Balita','G_Anak','G_Remaja','G_DewasaL']
MODEL_ORDER = ['RF','SVM','CNN','ELM','ELM-Ensemble','KELM','GA-ELM','PSO-ELM','GA-KELM','PSO-KELM']
NAMES = {'RF':'Random Forest','SVM':'SVM','CNN':'CNN 1D', **{n:n for n in MODEL_ORDER[3:]}}
def tambah_fitur(d):
    d = d.copy()
    d["MCH"]     = d["HGB"] / d["RBC"] * 10          # pg
    d["MCHC"]    = d["HGB"] / d["PCV"] * 100         # g/dL
    d["Mentzer"] = d["MCV"] / d["RBC"]               # indeks Mentzer
    d["logPLT"]  = np.log1p(d["PLT"]); d["logWBC"] = np.log1p(d["WBC"]); d["logUmur"] = np.log1p(d["Umur Total (Bulan)"])
    u = d["Umur Total (Bulan)"]
    grup = np.select([u < 60, u < 144, u < 180, d["JK"] == 1], ["Balita", "Anak", "Remaja", "DewasaL"], "DewasaP")
    for g in ["Balita", "Anak", "Remaja", "DewasaL"]:      # DewasaP = kategori pembanding
        d["G_" + g] = (grup == g).astype(int)
    return d


class ELMClassifier(ClassifierMixin, BaseEstimator):
    """Regularized ELM. n_estimators>1 -> ensemble ELM (rata-rata skor beberapa ELM dengan seed berbeda)."""
    def __init__(self, n_hidden=200, C=1.0, activation="sigmoid", weight_scale=1.0, n_estimators=1, random_state=None):
        self.n_hidden = n_hidden; self.C = C; self.activation = activation
        self.weight_scale = weight_scale; self.n_estimators = n_estimators; self.random_state = random_state

    def _act(self, Z):
        if self.activation == "sigmoid": return 1.0 / (1.0 + np.exp(-Z))
        if self.activation == "tanh":    return np.tanh(Z)
        if self.activation == "relu":    return np.maximum(Z, 0)
        raise ValueError(self.activation)

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        T = (y[:, None] == self.classes_[None, :]).astype(float) * 2 - 1      # target -1/+1
        rng = np.random.RandomState(self.random_state)
        self.models_ = []
        for _ in range(self.n_estimators):
            W = rng.normal(0, self.weight_scale / np.sqrt(X.shape[1]), (X.shape[1], self.n_hidden))
            b = rng.normal(0, self.weight_scale, self.n_hidden)
            H = self._act(X @ W + b)
            beta = np.linalg.solve(H.T @ H + np.eye(self.n_hidden) / self.C, H.T @ T)
            self.models_.append((W, b, beta))
        return self

    def decision_function(self, X):
        X = check_array(X)
        S = np.mean([self._act(X @ W + b) @ beta for W, b, beta in self.models_], axis=0)
        return S[:, 1] - S[:, 0] if len(self.classes_) == 2 else S

    def predict_proba(self, X):
        p1 = 1 / (1 + np.exp(-2 * self.decision_function(X)))     # skor -> (0,1); untuk AUC/ranking
        return np.c_[1 - p1, p1]

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


class KELMClassifier(ClassifierMixin, BaseEstimator):
    """Kernel ELM: alpha = (Omega + I/C)^-1 T ; skor = K(x, X_latih) alpha."""
    def __init__(self, C=1.0, kernel="rbf", gamma="scale", degree=2, coef0=1.0):
        self.C = C; self.kernel = kernel; self.gamma = gamma; self.degree = degree; self.coef0 = coef0

    def _K(self, A, B):
        if self.kernel == "rbf":       return rbf_kernel(A, B, gamma=self.gamma_)
        if self.kernel == "laplacian": return laplacian_kernel(A, B, gamma=self.gamma_)
        if self.kernel == "poly":      return polynomial_kernel(A, B, degree=self.degree, gamma=self.gamma_, coef0=self.coef0)
        raise ValueError(self.kernel)

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        self.gamma_ = 1.0 / (X.shape[1] * X.var()) if self.gamma == "scale" else self.gamma
        T = (y[:, None] == self.classes_[None, :]).astype(float) * 2 - 1
        self.X_ = X
        self.alpha_ = np.linalg.solve(self._K(X, X) + np.eye(len(X)) / self.C, T)
        return self

    def decision_function(self, X):
        S = self._K(check_array(X), self.X_) @ self.alpha_
        return S[:, 1] - S[:, 0] if len(self.classes_) == 2 else S

    def predict_proba(self, X):
        p1 = 1 / (1 + np.exp(-2 * self.decision_function(X)))
        return np.c_[1 - p1, p1]

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]



class ELMOptimizedClassifier(ClassifierMixin, BaseEstimator):
    """ELM klasifikasi dengan W dan b yang sudah dioptimasi oleh GA atau PSO."""
    def __init__(self, W=None, b=None, C=1.0):
        self.W = W
        self.b = b
        self.C = C

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("ELMOptimizedClassifier hanya mendukung klasifikasi biner.")
        self.W_ = np.asarray(self.W, dtype=float).copy()
        self.b_ = np.asarray(self.b, dtype=float).copy()
        H = 1.0 / (1.0 + np.exp(-np.clip(X @ self.W_.T + self.b_, -50, 50)))
        T = (y[:, None] == self.classes_[None, :]).astype(float) * 2 - 1
        self.beta_ = np.linalg.solve(
            H.T @ H + np.eye(H.shape[1]) / self.C,
            H.T @ T
        )
        return self

    def decision_function(self, X):
        X = check_array(X)
        H = 1.0 / (1.0 + np.exp(-np.clip(X @ self.W_.T + self.b_, -50, 50)))
        S = H @ self.beta_
        return S[:, 1] - S[:, 0]

    def predict_proba(self, X):
        s = np.clip(self.decision_function(X), -50, 50)
        p1 = 1.0 / (1.0 + np.exp(-2 * s))
        return np.c_[1 - p1, p1]

    def predict(self, X):
        return self.classes_[(self.decision_function(X) > 0).astype(int)]



def cnn_scores(weights, x):
    """Inference of the original 2 Conv1D / pool / flatten / dense network; no TF needed on cloud."""
    z = np.asarray(x, dtype=np.float32)[..., None]
    for kernel, bias in ((weights[0], weights[1]), (weights[2], weights[3])):
        k = kernel.shape[0]; left = (k-1)//2
        padded = np.pad(z, ((0,0),(left,k-1-left),(0,0)))
        z = np.maximum(sum(padded[:, j:j+z.shape[1], :] @ kernel[j] for j in range(k)) + bias, 0)
    n = z.shape[1]//2
    z = z[:, :2*n, :].reshape(z.shape[0], n, 2, z.shape[2]).max(axis=2).reshape(z.shape[0], -1)
    z = np.maximum(z @ weights[4] + weights[5], 0)
    z = np.clip(z @ weights[6] + weights[7], -80, 80)
    return (1/(1+np.exp(-z))).ravel()

def predict_bundle(bundle, raw, name):
    if list(bundle['features']) != FEATURES:
        raise ValueError('Urutan fitur tidak cocok dengan notebook.')
    x = tambah_fitur(raw)[FEATURES].to_numpy(float)
    if not np.isfinite(x).all(): raise ValueError('Fitur tidak valid.')
    x = bundle['scaler'].transform(x)
    if name == 'CNN':
        score = float(cnn_scores(bundle['weights'], x)[0]); pred = int(score > 0.5); kind = 'Skor sigmoid kelas 1'
    else:
        model = bundle['model']; pred = int(model.predict(x)[0])
        if hasattr(model, 'predict_proba'):
            score = float(model.predict_proba(x)[0, list(model.classes_).index(1)])
            kind = 'Proporsi suara kelas 1' if name=='RF' else 'Skor transformasi kelas 1'
        else:
            score = float(np.ravel(model.decision_function(x))[0]); kind = 'Margin keputusan (kelas 1)'
    return pred, score, kind
