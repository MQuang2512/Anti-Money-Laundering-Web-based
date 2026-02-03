import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
import xgboost as xgb
from data_preprocessing import AMLDataPreprocessor

# Load và preprocess data
preprocessor = AMLDataPreprocessor()
df = pd.read_csv('data/HI-Small_Trans.csv')
X, y = preprocessor.preprocess(df, is_training=True, has_target=True)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train XGBoost
model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'xgboost_aml_model.pkl')
joblib.dump(preprocessor, 'preprocessor.pkl')

print("Model trained and saved!")