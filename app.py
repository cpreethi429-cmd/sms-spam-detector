from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# Load dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only first two columns
df = df.iloc[:, :2]
df.columns = ["label", "message"]

# Convert labels
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Vectorize text
cv = CountVectorizer()
X = cv.fit_transform(df["message"])
y = df["label"]

# Train model
model = MultinomialNB()
model.fit(X, y)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    message = request.form["message"]

    msg_vec = cv.transform([message])
    result = model.predict(msg_vec)

    if result[0] == 1:
        output = "🚨 SPAM MESSAGE"
    else:
        output = "✅ NOT SPAM"

    return render_template("index.html", prediction=output)


if __name__ == "__main__":
    app.run(debug=True)