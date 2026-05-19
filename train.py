import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import joblib
filename="Untitled spreadsheet (1).xlsx"
df=pd.read_excel(filename)
print(df)
X=df['question']
Y=df['answer0']
model=Pipeline([
    
    ('tfidf',TfidfVectorizer()),
    
    ('classifier',MultinomialNB())
    
    ])
model.fit(X,Y)
joblib.dump(model,'model.pkl')
print("Model trained ")
