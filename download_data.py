import kagglehub
import shutil
import os

path = kagglehub.dataset_download('blastchar/telco-customer-churn')
print('Downloaded to:', path)

# Copy CSV to data/raw/
src = os.path.join(path, 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
dst = os.path.join('data', 'raw', 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
shutil.copy(src, dst)
print('Copied to:', dst)