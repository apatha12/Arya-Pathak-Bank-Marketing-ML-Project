from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.inspection import permutation_importance
p=Path('results'); p.mkdir(exist_ok=True)
df=pd.read_csv('bank-full.csv',sep=';'); print(df.shape,df.y.value_counts(),df.isna().sum().sum(),df.duplicated().sum()); print(df.describe().round(2)); print(df.select_dtypes('object').eq('unknown').sum())
X=df.drop(columns=['y','duration']); y=df.y.eq('yes').astype(int)
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
num=X.select_dtypes('number').columns.tolist(); cat=X.select_dtypes('object').columns.tolist()
def prep(): return ColumnTransformer([('numeric',StandardScaler(),num),('category',OneHotEncoder(handle_unknown='ignore'),cat)])
def save(name): plt.tight_layout(); plt.savefig(p/name,dpi=150); plt.close()
df.y.value_counts().plot.bar(rot=0,title='Subscription class counts'); plt.ylabel('Customers'); save('classes.png')
df.age.plot.hist(bins=25,title='Customer age distribution'); plt.xlabel('Age (years)'); save('age.png')
df.groupby('poutcome').y.apply(lambda s:s.eq('yes').mean()).sort_values().plot.bar(rot=0,title='Subscription rate by previous campaign outcome'); plt.ylabel('Fraction subscribing'); save('outcome.png')
models={'Logistic Regression':LogisticRegression(max_iter=1000),'Decision Tree':DecisionTreeClassifier(max_depth=8,min_samples_leaf=20,random_state=42),'Random Forest':RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=5,random_state=42,n_jobs=2)}
rows=[]; fitted={}; cv=StratifiedKFold(5,shuffle=True,random_state=42)
for name,model in models.items():
    pipe=make_pipeline(prep(),model); scores=cross_val_score(pipe,Xtr,ytr,cv=cv,scoring='roc_auc'); pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); prob=pipe.predict_proba(Xte)[:,1]; fitted[name]=pipe
    rows.append([name,accuracy_score(yte,pred),precision_score(yte,pred),recall_score(yte,pred),f1_score(yte,pred),roc_auc_score(yte,prob),scores.mean(),scores.std()]); print(rows[-1],flush=True)
    ConfusionMatrixDisplay.from_predictions(yte,pred,display_labels=['No','Yes'],colorbar=False); plt.title(name); save(name.replace(' ','_')+'.png')
results=pd.DataFrame(rows,columns=['Model','Accuracy','Precision','Recall','F1','ROC AUC','CV AUC','CV SD']); results.to_csv(p/'metrics.csv',index=False)
fig,ax=plt.subplots();
for name,pipe in fitted.items(): RocCurveDisplay.from_estimator(pipe,Xte,yte,name=name,ax=ax)
ax.plot([0,1],[0,1],'--',color='gray'); save('roc.png')
results.set_index('Model')[['Precision','Recall','F1']].plot.bar(rot=0,figsize=(8,4)); plt.ylim(0,1); save('comparison.png')
print('split',len(Xtr),len(Xte),yte.sum()); print(results.to_string(index=False))
