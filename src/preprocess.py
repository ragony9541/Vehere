import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans

df = pd.read_csv('aidt_school_features.csv')
print(f"shape: {df.shape}")

numeric_cols = [
    'student_count','class_count','teacher_total',
    'students_per_class','students_per_teacher',
    'transfer_out_count','transfer_in_count',
    'transfer_out_rate','transfer_in_rate',
    'gifted_lead_school_flag','population_decline_flag','population_attention_flag',
    'scale_burden_score','mobility_risk_score','regional_vulnerability_score',
    'ai_experience_score','aidt_readiness_score','support_need_score',
    'aidt_priority_score','latitude',
]

X = df[numeric_cols].copy()
for col in numeric_cols:
    X[col] = X[col].fillna(X[col].median())

scaler = RobustScaler()
X_scaled = np.clip(scaler.fit_transform(X.values), -5, 5).astype(np.float32)

print(f"정규화 후 min={X_scaled.min():.3f}  max={X_scaled.max():.3f}")
assert not np.isnan(X_scaled).any(), "NaN 있음!"
assert not np.isinf(X_scaled).any(), "Inf 있음!"

y2 = df['ai_lead_school_flag'].fillna(0).values.astype(np.float32)

kmeans_features = ['student_count','aidt_readiness_score','support_need_score','regional_vulnerability_score']
X_cl = np.clip(RobustScaler().fit_transform(X[kmeans_features].values), -5, 5)
km = KMeans(n_clusters=4, random_state=42, n_init=10)
y1 = km.fit_predict(X_cl).astype(np.int32)

print(f"클러스터 분포: {np.bincount(y1)}")
print(f"AI선도학교 비율: {y2.mean():.3f}")

N = X_scaled.shape[0]
X_scaled.reshape(N, 1, 20).tofile('data_X.bin')
y1.tofile('data_y1.bin')
y2.tofile('data_y2.bin')
print(f"저장 완료: N={N}")
