
from flask import Flask, request, jsonify, render_template_string
from emotion_pkg.emotion_detector import emotion_predictor, EmptyTextError

app = Flask(__name__)

HTML = """
<!doctype html>
<title>Emotion Detector</title>
<h2>Emotion Detector</h2>
<form method="post" action="/detect">
<textarea name="text" rows="5" cols="50">{{ text or "" }}</textarea><br>
<button>Analyze</button>
</form>
{% if error %}<p style="color:red;">Error: {{error}}</p>{% endif %}
{% if result %}
<h3>Top Emotion: {{ result.emotion }}</h3>
<pre>{{ result.scores | tojson(indent=2) }}</pre>
{% endif %}
"""

@app.get("/")
def index():
    return render_template_string(HTML, result=None, error=None, text=None)

@app.post("/detect")
def detect():
    text = request.form.get("text","")
    try:
        result = emotion_predictor(text)
        return render_template_string(HTML, result=result, error=None, text=text)
    except EmptyTextError as exc:
        return render_template_string(HTML, result=None, error=str(exc), text=text), 400

@app.get("/api/detect")
def api():
    text = request.args.get("text","")
    try:
        result = emotion_predictor(text)
        return jsonify(result)
    except EmptyTextError as exc:
        return jsonify({"error": str(exc)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080)
