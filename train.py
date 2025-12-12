import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB,MultinomialNB,BernoulliNB
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem.porter import PorterStemmer
import string
import pickle

ps=PorterStemmer()
cv=CountVectorizer()
tfid=TfidfVectorizer(max_features=3000)
gnb=GaussianNB()
mnb=MultinomialNB()
Bnb=BernoulliNB()
df = pd.read_csv(
    "C:\\Users\\ROHIT MUKHERJEE\\OneDrive\\Desktop\\Datasets\\spam.csv",
    encoding="latin1"
)
# print(df.head())
# print(df.info())
df=df.drop(columns=['Unnamed: 2','Unnamed: 3','Unnamed: 4'])


df=df.rename(columns={'v1':'target','v2':'text'})
le=LabelEncoder()
df['target']=le.fit_transform(df['target'])
# print(df.head())
df=df.drop_duplicates(keep='first')
# print(df['target'].value_counts())

df['num_chars']=df['text'].apply(len)
df['num_words']=df['text'].apply(lambda x: len(nltk.word_tokenize(x)))

def transform_text(text):
    text=text.lower()
    text=nltk.word_tokenize(text)
    y=[]
    for i in text:
        if i.isalnum():
            y.append(i)
    text=y[:]
    y.clear()
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(i)
    text=y[:]
    y.clear()
    for i in text:
        y.append(ps.stem(i))
    return " ".join(y)
        
        
df['transform']=df['text'].apply(transform_text)

X=tfid.fit_transform(df['transform']).toarray()
print(X.shape)

y=df['target'].values

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=2)

# gnb.fit(X_train,y_train)
# y_pred=gnb.predict(X_test)
# print(accuracy_score(y_test,y_pred))
# print(precision_score(y_test,y_pred))


mnb.fit(X_train,y_train)
y_pred=mnb.predict(X_test)
print(accuracy_score(y_test,y_pred))
print(precision_score(y_test,y_pred))

pickle.dump(tfid,open('tfid.pkl','wb'))
pickle.dump(mnb,open('mnb.pkl','wb'))




