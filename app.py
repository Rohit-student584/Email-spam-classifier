import streamlit as st
import pickle
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem.porter import PorterStemmer
import string
mnb=pickle.load(open('mnb.pkl','rb'))
tfid=pickle.load(open('tfid.pkl','rb'))
st.title('Email/Sms classifier')
ps=PorterStemmer()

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

input_text=st.text_input("Enter Message")
if st.button("Predict"):
    transform_sms=transform_text(input_text)
    vector_input=tfid.transform([transform_sms])
    result=mnb.predict(vector_input)
    if result==0:
     st.header("Not Spam")
    else:
     st.header("spam")
    
    

    
