import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score 
import pickle
from preprocess import clean_text

#load dataset
df=pd.read_csv("data\\spam.csv",encoding="latin-1")
df=df[['v1','v2']]
df.columns=['label','message']
df['label']=df['label'].map({'ham':0,'spam':1})
#Applying preprocessing
df['message']=df['message'].apply(clean_text)

#vectorize text
vectorizer=TfidfVectorizer()
X=vectorizer.fit_transform(df['message'])
y=df['label']

#train -text split
x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#train model
model=MultinomialNB()
model.fit(x_train,y_train)
#predictions
predictions=model.predict(x_test)

#Accuracy
accuracy=accuracy_score(y_test,predictions)
print("Accuracy:",accuracy)

#save model
pickle.dump(model,open("spam_model.pkl","wb"))
pickle.dump(vectorizer,open("vectorizer.pkl","wb"))










