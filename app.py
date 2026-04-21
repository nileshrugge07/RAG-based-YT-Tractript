from flask import Flask, render_template, request, session
from utils import get_transcript, extract_video_id
from rag import build_rag, ask_question

app = Flask(__name__)
app.secret_key = "secret123"

retriever = None
llm = None
video_id = None


@app.route("/", methods=["GET", "POST"])
def index():
    global retriever, llm, video_id

    if "history" not in session:
        session["history"] = []

    answer = ""

    if request.method == "POST":

        if "url" in request.form:
            url = request.form["url"]
            video_id = extract_video_id(url)

            transcript_data = get_transcript(url)

            retriever, llm = build_rag(transcript_data)

            session["history"] = []
            answer = "✅ Video ready!"

        elif "question" in request.form:
            question = request.form["question"]

            if retriever:
                answer = ask_question(retriever, llm, question)
                session["history"].append((question, answer))

    return render_template(
        "index.html",
        answer=answer,
        history=session["history"],
        video_id=video_id
    )


if __name__ == "__main__":
    app.run(debug=True)