import pandas as pd
import numpy as np

# Create a sample training dataset
data_train = {
    'feature1': np.random.randn(1000),
    'feature2': np.random.rand(1000) * 100,
    'feature3': np.random.randint(0, 100, 1000),
    'feature4': np.random.normal(0, 1, 1000)
}
train_df = pd.DataFrame(data_train)
train_df.to_csv('train.csv', index=False)

# Create a sample live dataset with drift in feature4
data_live = {
    'feature1': np.random.randn(1000),
    'feature2': np.random.rand(1000) * 100,
    'feature3': np.random.randint(0, 100, 1000),
    'feature4': np.random.normal(5, 1, 1000)  # Drifted feature
}
live_df = pd.DataFrame(data_live)
live_df.to_csv('live.csv', index=False)
