import pandas as pd
import numpy as np
from sktime.transformations.series.vmd import VmdTransformer

# Create dummy data
np.random.seed(42)
data = np.sin(np.linspace(0, 10, 100)) + np.random.normal(0, 0.1, 100)
series = pd.Series(data)

transformer = VmdTransformer(K=4, alpha=2000)
modes = transformer.fit_transform(series)

print(type(modes))
if isinstance(modes, pd.DataFrame):
    print(modes.head())
    print("Columns:", modes.columns)
