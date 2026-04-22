import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import joblib
from sklearn.metrics import accuracy_score, classification_report
from src.data_preprocess import load_titanic

print("=== 开始测试 ===")

# 加载模型和标准化器
print("1. 加载模型...")
svm = joblib.load('models/svm_titanic.pkl')
scaler = joblib.load('models/scaler_titanic.pkl')

# 加载测试数据
print("2. 加载测试数据...")
# 如果你的文件名不是 train.csv/test.csv，请根据实际情况修改
X_train, y_train, X_test, y_test = load_titanic('data/titanic/train.csv', 'data/titanic/test.csv')

print(f"3. 测试集大小: {X_test.shape}")
X_test_scaled = scaler.transform(X_test)

print("4. 预测...")
y_pred = svm.predict(X_test_scaled)

# 计算准确率
acc = accuracy_score(y_test, y_pred)
print(f"5. 测试集准确率: {acc:.4f}")

print("\n分类报告:")
print(classification_report(y_test, y_pred))

# 保存结果
import os
os.makedirs('results', exist_ok=True)
with open('results/accuracy.txt', 'a') as f:
    f.write(f"svm_titanic: {acc:.4f}\n")

print("6. 结果已保存至 results/accuracy.txt")