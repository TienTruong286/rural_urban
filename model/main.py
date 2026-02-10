import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
import numpy as np


def load_data():
    """
    Load rural and urban data separately
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    rural_path = os.path.join(script_dir, "..", "data", "rural.csv")
    urban_path = os.path.join(script_dir, "..", "data", "urban.csv")
    
    rural_data = pd.read_csv(rural_path)
    urban_data = pd.read_csv(urban_path)
    
    print(f"Rural samples: {len(rural_data)}")
    print(f"Urban samples: {len(urban_data)}")
    
    return rural_data, urban_data


def prepare_features(data, exclude_cols=['GEO_ID', 'Profile', 'RUCC', 'LSD']):
    """
    Prepare features for training
    Excludes: GEO_ID, Profile (target), RUCC, and LSD
    """
    # Get feature columns
    feature_cols = [col for col in data.columns if col not in exclude_cols]
    
    X = data[feature_cols]
    y = data['Profile']
    
    print(f"Features: {feature_cols}")
    print(f"Number of features: {len(feature_cols)}")
    print(f"Profile distribution:\n{y.value_counts().sort_index()}")
    
    return X, y, feature_cols


def train_model(X, y, model_name, n_classes):
    """
    Train Random Forest model with hyperparameter tuning
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name} Model - Random Forest Classifier")
    print(f"Number of classes (Profiles): {n_classes}")
    print('='*60)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest with optimized parameters
    print("\nTraining Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=200,           # More trees for better performance
        max_depth=20,               # Deep enough to capture patterns
        min_samples_split=5,        # Prevent overfitting
        min_samples_leaf=2,         # Minimum samples at leaf
        max_features='sqrt',        # Use sqrt of features at each split
        class_weight='balanced',    # Handle imbalanced classes
        random_state=42,
        n_jobs=-1                   # Use all CPU cores
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluate on test set
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f'\nTest Set Accuracy: {accuracy:.4f}')
    
    # Training accuracy
    y_train_pred = model.predict(X_train_scaled)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    print(f'Training Set Accuracy: {train_accuracy:.4f}')
    
    print('\nClassification Report:')
    profile_names = [f'Profile {i}' for i in sorted(y.unique())]
    print(classification_report(y_test, y_pred, target_names=profile_names))
    
    print('\nConfusion Matrix:')
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # Confusion matrix with percentages
    print('\nConfusion Matrix (Percentages):')
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    for i, row in enumerate(cm_percent):
        print(f"Profile {sorted(y.unique())[i]}: {' '.join([f'{val:5.1f}%' for val in row])}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print('\nTop 15 Most Important Features:')
    print(feature_importance.head(15).to_string(index=False))
    
    # Model performance metrics
    print(f'\n{"="*60}')
    print(f"Model Performance Summary:")
    print(f"  - Algorithm: Random Forest")
    print(f"  - Number of trees: {model.n_estimators}")
    print(f"  - Test Accuracy: {accuracy:.4f}")
    print(f"  - Training Accuracy: {train_accuracy:.4f}")
    print(f"  - Overfitting gap: {(train_accuracy - accuracy):.4f}")
    print('='*60)
    
    return model, scaler, feature_importance


def save_models(model, scaler, feature_cols, feature_importance, prefix, n_classes):
    """
    Save trained model, scaler, feature columns, and metadata
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    model_path = os.path.join(script_dir, f"{prefix}_model.pkl")
    scaler_path = os.path.join(script_dir, f"{prefix}_scaler.pkl")
    features_path = os.path.join(script_dir, f"{prefix}_features.pkl")
    importance_path = os.path.join(script_dir, f"{prefix}_feature_importance.csv")
    metadata_path = os.path.join(script_dir, f"{prefix}_metadata.pkl")
    
    # Save model and scaler
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    
    with open(features_path, 'wb') as f:
        pickle.dump(feature_cols, f)
    
    # Save feature importance
    feature_importance.to_csv(importance_path, index=False)
    
    # Save metadata
    metadata = {
        'n_classes': n_classes,
        'algorithm': 'RandomForest',
        'n_features': len(feature_cols)
    }
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f'\n{prefix.upper()} Model saved to: {model_path}')
    print(f'{prefix.upper()} Scaler saved to: {scaler_path}')
    print(f'{prefix.upper()} Features saved to: {features_path}')
    print(f'{prefix.upper()} Feature Importance saved to: {importance_path}')
    print(f'{prefix.upper()} Metadata saved to: {metadata_path}')


def main():
    """
    Main function to train separate Random Forest models for rural and urban profile prediction
    """
    print("="*60)
    print("Rural/Urban Profile Prediction Model Training")
    print("Training SEPARATE Random Forest models for Rural and Urban areas")
    print("Note: RUCC and LSD are excluded from features")
    print("="*60)
    
    # Load data
    print("\n1. Loading data...")
    rural_data, urban_data = load_data()
    
    # Check profile distribution
    print("\n2. Analyzing profile distributions...")
    print(f"\nRural - Profile distribution:\n{rural_data['Profile'].value_counts().sort_index()}")
    print(f"\nUrban - Profile distribution:\n{urban_data['Profile'].value_counts().sort_index()}")
    
    n_rural_profiles = rural_data['Profile'].nunique()
    n_urban_profiles = urban_data['Profile'].nunique()
    
    print(f"\nRural has {n_rural_profiles} profiles")
    print(f"Urban has {n_urban_profiles} profiles")
    
    # Prepare features for RURAL
    print("\n3. Preparing RURAL features (excluding RUCC and LSD)...")
    X_rural, y_rural, rural_features = prepare_features(rural_data)
    
    # Train RURAL model
    print("\n4. Training RURAL model...")
    rural_model, rural_scaler, rural_importance = train_model(
        X_rural, y_rural, "RURAL", n_rural_profiles
    )
    
    # Save RURAL model
    print("\n5. Saving RURAL model...")
    save_models(
        rural_model, rural_scaler, rural_features, 
        rural_importance, "rural", n_rural_profiles
    )
    
    print("\n" + "="*60)
    
    # Prepare features for URBAN
    print("\n6. Preparing URBAN features (excluding RUCC and LSD)...")
    X_urban, y_urban, urban_features = prepare_features(urban_data)
    
    # Train URBAN model
    print("\n7. Training URBAN model...")
    urban_model, urban_scaler, urban_importance = train_model(
        X_urban, y_urban, "URBAN", n_urban_profiles
    )
    
    # Save URBAN model
    print("\n8. Saving URBAN model...")
    save_models(
        urban_model, urban_scaler, urban_features,
        urban_importance, "urban", n_urban_profiles
    )
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print("\nFiles created:")
    print("RURAL:")
    print("  - rural_model.pkl (Random Forest)")
    print("  - rural_scaler.pkl")
    print("  - rural_features.pkl")
    print("  - rural_feature_importance.csv")
    print("  - rural_metadata.pkl")
    print("\nURBAN:")
    print("  - urban_model.pkl (Random Forest)")
    print("  - urban_scaler.pkl")
    print("  - urban_features.pkl")
    print("  - urban_feature_importance.csv")
    print("  - urban_metadata.pkl")
    print("\nNote: RUCC and LSD have been excluded from all models")
    print(f"Rural model predicts {n_rural_profiles} profiles")
    print(f"Urban model predicts {n_urban_profiles} profiles")
    print("="*60)


if __name__ == '__main__':
    main()