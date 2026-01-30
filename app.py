import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import numpy as np
import os

# Load the dataset
csv_file = 'Food_Nutrition_Dataset.csv'
df = pd.read_csv(csv_file)

print("Dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

print("\nColumn names and types:")
print(df.dtypes)

print("\nMissing values before handling:")
print(df.isnull().sum())

# Handle missing values
# Fill numerical columns with median
numerical_cols = df.select_dtypes(include=[np.number]).columns
for col in numerical_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Fill categorical columns with mode
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown', inplace=True)

print("\nMissing values after handling:")
print(df.isnull().sum())

# Encode categorical columns
label_encoders = {}
for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        print(f"\nEncoded '{col}':")
        print(f"  Original values: {le.classes_}")

print("\nDataset after encoding:")
print(df.head())

# Separate features and target
# Remove the 'food_name' column as it's just an identifier
X = df.drop(['calories', 'food_name'], axis=1)
y = df['calories']

print("\nFeatures (X) shape:", X.shape)
print("Target (y) shape:", y.shape)

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget (calories) statistics:")
print(f"  Min: {y.min()}")
print(f"  Max: {y.max()}")
print(f"  Mean: {y.mean():.2f}")
print(f"  Std: {y.std():.2f}")

# Optional: Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set size: {X_train.shape}")
print(f"Testing set size: {X_test.shape}")

# Display sample data
print("\nSample training data:")
print(X_train.head())
print("\nSample target values:")
print(y_train.head())

# ===========================
# Train Random Forest Regressor
# ===========================
print("\n" + "="*60)
print("TRAINING RANDOM FOREST REGRESSOR")
print("="*60)

# Initialize the model with optimal parameters
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1  # Use all available processors
)

print("\nTraining the model...")
rf_model.fit(X_train, y_train)
print("Model training completed!")

# Make predictions on both training and testing sets
y_train_pred = rf_model.predict(X_train)
y_test_pred = rf_model.predict(X_test)

# ===========================
# Model Evaluation
# ===========================
print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

# Calculate metrics for training set
train_mae = mean_absolute_error(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)

# Calculate metrics for testing set
test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)

print("\nTraining Set Metrics:")
print(f"  Mean Absolute Error (MAE): {train_mae:.4f}")
print(f"  Root Mean Squared Error (RMSE): {train_rmse:.4f}")
print(f"  R² Score: {train_r2:.4f}")

print("\nTesting Set Metrics:")
print(f"  Mean Absolute Error (MAE): {test_mae:.4f}")
print(f"  Root Mean Squared Error (RMSE): {test_rmse:.4f}")
print(f"  R² Score: {test_r2:.4f}")

# Feature importance
print("\nTop 10 Feature Importance:")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print(feature_importance.head(10).to_string(index=False))

# ===========================
# Save the Model
# ===========================
print("\n" + "="*60)
print("SAVING MODEL")
print("="*60)

model_path = 'random_forest_calories_model.pkl'
label_encoders_path = 'label_encoders.pkl'
feature_columns_path = 'feature_columns.pkl'

# Save the trained model
joblib.dump(rf_model, model_path)
print(f"\n✓ Model saved to: {model_path}")

# Save the label encoders for later use in dashboard
joblib.dump(label_encoders, label_encoders_path)
print(f"✓ Label encoders saved to: {label_encoders_path}")

# Save feature column names for later use
joblib.dump(X.columns.tolist(), feature_columns_path)
print(f"✓ Feature columns saved to: {feature_columns_path}")

# Save evaluation metrics
metrics = {
    'train_mae': train_mae,
    'train_rmse': train_rmse,
    'train_r2': train_r2,
    'test_mae': test_mae,
    'test_rmse': test_rmse,
    'test_r2': test_r2
}
joblib.dump(metrics, 'model_metrics.pkl')
print(f"✓ Metrics saved to: model_metrics.pkl")

print("\n" + "="*60)
print("TRAINING COMPLETE!")
print("="*60)
print(f"\nAll files saved in: {os.getcwd()}")
print("You can now use these files in your dashboard application.")

