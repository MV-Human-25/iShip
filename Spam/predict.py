import pickle

model = pickle.load(
    open("spam_model.pkl", "rb")
)

vectorizer = pickle.load(
    open("vectorizer.pkl", "rb")
)

email = input("Enter message: ")

email_vector = vectorizer.transform([email])

prediction = model.predict(email_vector)
spam_probability = model.predict_proba(email_vector)[0][1] * 100
print(f"Spam Probability: {spam_probability:.2f}%")

if prediction[0] == 1:
    print("The message is identified as a SPAM")
else:
    print("The message is NOT identified as a SPAM")