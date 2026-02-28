import pickle
model=pickle.load(open("spam_model.pkl","rb"))
vectorizer=pickle.load(open("vectorizer.pkl","rb"))
def predict_message(message):
    vector=vectorizer.transform([message])
    prediction=model.predict(vector)
    if prediction[0]==1:
        return "spam"
    else:
        return "ham"
#text prediction
if __name__=="__main__":
    msg=input("Enter a message:")
    result=predict_message(msg)
    print("prediction:",result)
