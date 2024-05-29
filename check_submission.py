import pandas as pd
import numpy as np

def validate(s, template):
    if not s.columns.equals(template.columns) or not s.id.equals(template.id) or not s.id.is_unique:
        raise ValueError('Invalid columns or row IDs')
    values = s.iloc[:,1:].to_numpy(dtype=float)
    if not (np.isfinite(values) & (values>=0) & (values<=1)).all():
        raise ValueError('Invalid probability')

if __name__ == '__main__':
    s = pd.read_csv('output/submission.csv')
    validate(s, pd.read_csv('data/sample_submission.csv'))
    print(len(s), 'rows OK')
