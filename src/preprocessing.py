import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
                         #1. Import Train data
DATA_DIR = r'D:\Faiaz_codes\Faiaz\ML\CICIoV2024_Decimal'

files = [
    "decimal_benign.csv",
    "decimal_Dos.csv",
    "decimal_spoofing-GAS.csv",
    "decimal_spoofing-RPM.csv",
    "decimal_spoofing-SPEED.csv",
    "decimal_spoofing-STEERING_WHEEL.csv"
]

datas = []

for file in files:
    data = pd.read_csv(os.path.join(DATA_DIR, file), low_memory=False)
    print(file, data.shape)
    datas.append(data)

train_data = pd.concat(datas, ignore_index=True)

                          #2 Take Binary Label as Output

train_data['BinaryLabel'] = train_data['label'].apply(
    lambda x: 0 if x == 'BENIGN' else 1
)
print(train_data.columns)
print(train_data.head())
print(train_data['BinaryLabel'].value_counts())


y = train_data['BinaryLabel']
X = train_data[
    ['DATA_0','DATA_1','DATA_2','DATA_3',
     'DATA_4','DATA_5','DATA_6','DATA_7']
]

                    # 3 Train_test Split

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(y_train.value_counts(normalize=True))
print(y_test.value_counts(normalize=True))

                #4. Preprocessiong

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

num_preprocessor = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

from sklearn.compose import ColumnTransformer

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_preprocessor, X.columns)
    ],
    remainder='drop'
)

