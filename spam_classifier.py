import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

 
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep="\t", names=["label", "message"])

 
X = df['message']
y = df['label'].map({'ham':0, 'spam':1})

cv = CountVectorizer()
X_vec = cv.fit_transform(X)

 
X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2)
model = MultinomialNB()
model.fit(X_train, y_train)

 
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")

 
msg = input("Enter a message to classify: ")
msg_vec = cv.transform([msg])
print ("Spam" if model.predict(msg_vec)[0] else "Not Spam")