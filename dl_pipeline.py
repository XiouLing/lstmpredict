import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, precision_recall_curve, f1_score
from tensorflow_addons.losses import SigmoidFocalCrossEntropy

from main import y_train

# 讀資料
df_ml = pd.read_csv("prediction_results.csv")
features = ['machine_ages','cpu_usage','memory_usage','temperature','network_traffic',
            'power_consumption','num_executed_instructions','execution_time','energy_efficiency',
            'uptime','repair_count','is_under_warranty','avg_temp_change_per_hr','carbon_emission_proxy']
target = 'true_label'

# 標準化
scaler = StandardScaler()
df_ml[features] = scaler.fit_transform(df_ml[features])

# 建立滑動視窗
window_size = 30
X, y = [], []
for vm in df_ml['vm_id'].unique():
    df_vm = df_ml[df_ml['vm_id']==vm].sort_values('timestamp')
    print(f"{vm} has {len(df_vm)} rows")
    if len(df_vm) <= window_size:
        print(f"Skipping {vm}, not enough data")
        continue
    for i in range(len(df_vm) - window_size):
        X.append(df_vm[features].iloc[i:i+window_size].values.astype(np.float32))
        y.append(df_vm[target].iloc[i+window_size])

X = np.array(X)
y = np.array(y)
print(f"Final X shape: {X.shape}, y shape: {y.shape}")
# 分割訓練/測試集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)
#找少數類的index
minority_idx=np.where(y_train==1)[0]
#取出少數類樣本
X_minority=X_train[minority_idx]
y_minority=y_train[minority_idx]
#加噪音
noise_level=0.01
X_aug=X_minority+np.random.normal(0,noise_level,X_minority.shape)
y_aug=np.ones(len(X_aug))#class1
X_aug=np.clip(X_aug,-3,3)#限制噪音
#合併原本資料
X_train_new=np.vstack([X_train,X_aug])
y_train_new=np.concatenate([y_train,y_aug])
# 建立 LSTM 模型
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(30,14)),
    Dropout(0.2),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dense(1, activation='sigmoid')
])

# 編譯模型
model.compile(
    optimizer='adam',
    loss=SigmoidFocalCrossEntropy(),
    metrics=['accuracy']
)

# 訓練模型
early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
history = model.fit(
    X_train_new, y_train_new,
    validation_split=0.2,  # 用 20% 當驗證集
    epochs=20,
    batch_size=64,
    callbacks=[early_stop]
)

# 預測
y_pred_prob = model.predict(X_test)

# 找最佳閾值
precision, recall, thresholds = precision_recall_curve(y_test, y_pred_prob)
f1_scores = 2*(precision*recall)/(precision+recall+1e-7)
best_thresh = thresholds[np.argmax(f1_scores)]
print("最佳閾值(max F1):", best_thresh)

# 使用最佳閾值分類
y_pred = (y_pred_prob >= best_thresh).astype(int)

# 評估
print("分類報告:\n", classification_report(y_test, y_pred))
print(f"ROC AUC: {roc_auc_score(y_test, y_pred_prob):.4f}")
print(f"PR AUC: {average_precision_score(y_test, y_pred_prob):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred):.4f}")
#儲存模型
model.save('lstm_model.h5')
#儲存標準化器
joblib.dump(scaler,'lstm_scaler.pkl')
df_ml.to_csv('lstm_input_data.csv', index=False)