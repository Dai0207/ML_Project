import joblib
from sklearn.preprocessing import StandardScaler
from src.data_preprocess import load_titanic
from src.SVM import SVM

# 加载数据
X_train, y_train, X_test, y_test = load_titanic('data/titanic/train.csv', 'data/titanic/test.csv')

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 训练 SVM
svm = SVM(kernel='rbf', C=1.0, gamma='scale')
svm.train(X_train_scaled, y_train)

# 保存模型和标准化器
svm.save('models/svm_titanic.pkl')
joblib.dump(scaler, 'models/scaler_titanic.pkl')

print("模型已保存至 models/svm_titanic.pkl 和 models/scaler_titanic.pkl")