
from preprocessing import X_train, X_test, y_train, y_test, num_preprocessor
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt

models = {
    "LR": LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
        ),

    "RF": RandomForestClassifier(
            n_estimators=50,
            max_depth=15,
            class_weight='balanced',
            n_jobs=-1,
            random_state=42
            ),

    "XGB": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='binary:logistic',
            eval_metric='logloss',
            tree_method='hist',
            n_jobs=-1,
            random_state=42
        )}


           # PREDICT

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    matthews_corrcoef
)


for name, model in models.items():

    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(f"{'='*50}")

    pipeline = Pipeline([
        ('preprocessor', num_preprocessor),
        ('model', model)
    ])
    pipeline.fit(X_train, y_train)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    THRESHOLD = 0.3
    y_pred = (y_proba >= THRESHOLD).astype(int)

    cm = confusion_matrix(y_test, y_pred)

    print(cm)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['BENIGN', 'ATTACK']
    )

    disp.plot(cmap='Blues', values_format='d')
    plt.title(f"Confusion Matrix CICIoV2024 Binary for Model: {name}")
    plt.show()
    print(f"Confusion Matrix: {cm}")
    print(classification_report(y_test, y_pred))

    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.4f}%")

    roc_auc = roc_auc_score(y_test, y_proba)
    print(f"ROC-AUC: {roc_auc:.4f}")

    mcc = matthews_corrcoef(y_test, y_pred)
    print(f"MCC score: {mcc} ")

