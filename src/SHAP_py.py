import numpy as np
import shap
import matplotlib.pyplot as plt
 
INDIM   = 20
DMODEL  = 128
FFN     = 512
KMAXOUT = 2
NLAYERS = 3
NCLASS  = 4
EPS     = 1e-5
 
PREFIX = "best"

def load(name, shape):
    return np.fromfile(f"{PREFIX}_{name}.bin", dtype=np.float32).reshape(shape)
 
emb_w = load("emb_w", (INDIM, DMODEL))
emb_b = load("emb_b", (DMODEL,))
h1_w  = load("h1_w",  (DMODEL, NCLASS))
h1_b  = load("h1_b",  (NCLASS,))
h2_w  = load("h2_w",  (DMODEL,))
h2_b  = load("h2_b",  (1,))
 
enc = []
for li in range(NLAYERS):
    layer = {
        "wq": load(f"enc{li}_wq", (KMAXOUT, DMODEL, DMODEL)),
        "wk": load(f"enc{li}_wk", (KMAXOUT, DMODEL, DMODEL)),
        "wv": load(f"enc{li}_wv", (KMAXOUT, DMODEL, DMODEL)),
        "bq": load(f"enc{li}_bq", (KMAXOUT, DMODEL)),
        "bk": load(f"enc{li}_bk", (KMAXOUT, DMODEL)),
        "bv": load(f"enc{li}_bv", (KMAXOUT, DMODEL)),
        "wo": load(f"enc{li}_wo", (DMODEL, DMODEL)),
        "bo": load(f"enc{li}_bo", (DMODEL,)),
        "g1": load(f"enc{li}_g1", (DMODEL,)),
        "b1": load(f"enc{li}_b1", (DMODEL,)),
        "w1": load(f"enc{li}_w1", (KMAXOUT, DMODEL, FFN)),
        "bb1": load(f"enc{li}_bb1", (KMAXOUT, FFN)),
        "w2": load(f"enc{li}_w2", (KMAXOUT, FFN, DMODEL)),
        "bb2": load(f"enc{li}_bb2", (KMAXOUT, DMODEL)),
        "g2": load(f"enc{li}_g2", (DMODEL,)),
        "b2": load(f"enc{li}_b2", (DMODEL,)),
    }
    enc.append(layer)
 
print("로딩 완료")

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))
 
def maxout(x, w, b):
    """x: (N,I)  w: (K,I,O)  b: (K,O)  ->  (N,O), max over K"""
    K = w.shape[0]
    outs = [x @ w[k] + b[k] for k in range(K)]
    return np.max(np.stack(outs, axis=0), axis=0)
 
def layernorm(x, g, b, eps=EPS):
    """x: (N,D) 행별로 정규화 (k_ln 커널과 동일)"""
    mu  = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    return g * (x - mu) / np.sqrt(var + eps) + b
 
def positional_encoding(x):
    """
    k_fused_pe 커널 재현.
    SEQ=1 이므로 위치 p=0 → sin(0)=0, cos(0)=1
    즉 홀수 인덱스(d+1)에만 1.0이 더해짐.
    """
    x = x.copy()
    x[:, 1::2] += 1.0
    return x
 
def encoder_layer(x, layer):
    """
    encoder_fwd 커널 재현.
    SEQ=1 이라 어텐션은 사실상 V를 그대로 통과시키는 것과 동일
    (softmax over 1 token = 1 이므로 가중합 = V 자기 자신).
    """
    V = maxout(x, layer["wv"], layer["bv"])
    mha_out = V @ layer["wo"] + layer["bo"]
    res1 = x + mha_out
    ln1  = layernorm(res1, layer["g1"], layer["b1"])
 
    ffn_mid = maxout(ln1, layer["w1"], layer["bb1"])
    ffn_out = maxout(ffn_mid, layer["w2"], layer["bb2"])
    res2 = ln1 + ffn_out
    ln2  = layernorm(res2, layer["g2"], layer["b2"])
    return ln2
 
def model_forward_h2(X):
    """
    model_fwd 전체 재현 (h2 브랜치, AI중점학교 이진분류 확률만 반환).
    X: (N, INDIM)
    """
    h = X @ emb_w + emb_b
    h = positional_encoding(h)
    for li in range(NLAYERS):
        h = encoder_layer(h, enc[li])
    cls = h
    logit2 = cls @ h2_w + h2_b
    return sigmoid(logit2)
 
def model_forward_h1(X):
    """4-class 클러스터 소프트맥스 확률까지 필요할 때 사용"""
    h = X @ emb_w + emb_b
    h = positional_encoding(h)
    for li in range(NLAYERS):
        h = encoder_layer(h, enc[li])
    cls = h
    logit1 = cls @ h1_w + h1_b
    ex = np.exp(logit1 - logit1.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)

feature_names = [
    'student_count','class_count','teacher_total',
    'students_per_class','students_per_teacher',
    'transfer_out_count','transfer_in_count',
    'transfer_out_rate','transfer_in_rate',
    'gifted_lead_school_flag','population_decline_flag','population_attention_flag',
    'scale_burden_score','mobility_risk_score','regional_vulnerability_score',
    'ai_experience_score','aidt_readiness_score','support_need_score',
    'aidt_priority_score','latitude',
]
 
X = np.fromfile('data_X.bin', dtype=np.float32).reshape(-1, INDIM)
 
try:
    y2 = np.fromfile('data_y2.bin', dtype=np.float32)
    pred2 = model_forward_h2(X).ravel()
    pred_label = (pred2 > 0.5).astype(np.float32)
    acc2 = (pred_label == y2).mean()
    print(f"[검증] 정확도: {acc2*100:.2f}%  (val, train+val)")
except FileNotFoundError:
    print("[검증] data_y2.bin 없음")

np.random.seed(42)
background = X[np.random.choice(len(X), 100, replace=False)]
explainer = shap.KernelExplainer(model_forward_h2, background)
shap_values = explainer.shap_values(X[:500], nsamples=100)
 
plt.figure()
shap.summary_plot(shap_values, X[:500], feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig('shap_summary_full.png', dpi=150, bbox_inches='tight')
print("저장완료: shap_summary_full.png")
