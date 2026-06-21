from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load trained model + vectorizer
model = joblib.load("model.pkl")
cv = joblib.load("vectorizer.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    message = request.form["message"]

    # convert text to vector
    msg_vec = cv.transform([message])

    # prediction
    result = model.predict(msg_vec)

    # probability (confidence)
    prob = model.predict_proba(msg_vec)[0]

    spam_prob = prob[1] * 100
    ham_prob = prob[0] * 100

    # decide output
    if result[0] == 1:
        output = f"🚨 SPAM MESSAGE ({spam_prob:.2f}% confidence)"
        color = "red"
    else:
        output = f"✅ NOT SPAM ({ham_prob:.2f}% confidence)"
        color = "green"

    return render_template("index.html", prediction=output, color=color)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)