import csv, io, json, os, re, secrets, sqlite3, uuid, base64
from functools import wraps
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import rl_agent
from flask import Flask, render_template, request, jsonify, send_from_directory, Response, abort, g, session, redirect, url_for
from werkzeug.security import generate_password_hash, check_password_hash

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "model"
DATA = Path(os.environ.get("DATA_DIR") or ROOT / "data")   # set DATA_DIR to a mounted volume to keep data online
UPLOADS = DATA / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
INFO = json.loads((ROOT / "diseases.json").read_text(encoding="utf-8"))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
MIN_CONFIDENCE = 0.55

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
KEY = DATA / "secret.key"
if not os.environ.get("SECRET_KEY") and not KEY.exists():
    KEY.write_text(secrets.token_hex(32))
ADMIN_NAME = os.environ.get("ADMIN_USERNAME", "").strip().lower()   # optional: only this name becomes admin
app.config.update(SECRET_KEY=os.environ.get("SECRET_KEY") or KEY.read_text(), SESSION_COOKIE_HTTPONLY=True,
                  SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_SECURE=bool(os.environ.get("RENDER") or os.environ.get("RAILWAY_ENVIRONMENT")))
USERNAME = re.compile(r"^[a-z0-9_]{3,30}$")
OPEN_PAGES = {"login", "register", "static"}
_model = None


def load_model():
    global _model
    if _model is None and (MODEL_DIR / "model.onnx").exists() and (MODEL_DIR / "labels.json").exists():
        import onnxruntime as ort
        _model = (ort.InferenceSession(str(MODEL_DIR / "model.onnx"), providers=["CPUExecutionProvider"]),
                  json.loads((MODEL_DIR / "labels.json").read_text()))
    return _model


def db():
    if "db" not in g:
        g.db = sqlite3.connect(DATA / "history.db")
        g.db.row_factory = sqlite3.Row
        g.db.execute("""CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY, created TEXT, image TEXT,
                        crop TEXT, disease TEXT, key TEXT, confidence REAL, healthy INTEGER, top3 TEXT)""")
        g.db.execute("""CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE,
                        password TEXT, role TEXT, created TEXT)""")
        have = {r["name"] for r in g.db.execute("PRAGMA table_info(scans)")}
        for col, kind in (("state", "TEXT"), ("arm", "TEXT"), ("feedback", "INTEGER"), ("user_id", "INTEGER")):
            if col not in have:
                g.db.execute(f"ALTER TABLE scans ADD COLUMN {col} {kind}")
    return g.db


@app.teardown_appcontext
def close_db(_):
    if "db" in g:
        g.pop("db").close()


def info_for(label):
    crop, name = label.split("__", 1)
    plain = name.replace(" ", "")
    for key, item in INFO.items():
        if any(a.replace(" ", "") in plain for a in item["match"]):
            return dict(item, crop=crop, key=label)
    return dict(INFO["unknown"], crop=crop, key=label, name=name.title(), name_ur=name.title())


def looks_like_plant(img):
    """Rough colour check: share of green / yellow / brown pixels."""
    h, s, v = [np.asarray(c, np.float32) for c in img.resize((128, 128)).convert("HSV").split()]
    plant = (h >= 10) & (h <= 120) & (s > 50) & (v > 40)
    return plant.mean() >= 0.12


def prepare(img):
    arr = np.asarray(img.resize((224, 224), Image.BILINEAR), np.float32) / 255.0
    return ((arr - MEAN) / STD).transpose(2, 0, 1)


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def probabilities(session, batch):
    return softmax(session.run(None, {"input": batch})[0])


def heatmap(session, x, cls, base, img, grid=7):
    """Occlusion map: hide each patch and measure how much the confidence drops."""
    size = 224 // grid
    batch = np.repeat(x[None], grid * grid, axis=0)
    for i in range(grid * grid):
        r, c = divmod(i, grid)
        batch[i, :, r * size:(r + 1) * size, c * size:(c + 1) * size] = 0
    probs = np.concatenate([probabilities(session, batch[i:i + 7]) for i in range(0, len(batch), 7)])   # small chunks save memory
    drop = np.clip(base - probs[:, cls], 0, None).reshape(grid, grid)
    if drop.max() < 0.01:
        return None
    mask = Image.fromarray((drop / drop.max() * 170).astype(np.uint8)).resize(img.size, Image.BICUBIC)
    out = Image.composite(Image.new("RGB", img.size, (230, 30, 30)), img, mask)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.before_request
def guard():
    g.user = None
    if session.get("uid"):
        g.user = db().execute("SELECT * FROM users WHERE id=?", (session["uid"],)).fetchone()
        if g.user is None:
            session.clear()
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    if request.method == "POST":
        sent = request.headers.get("X-CSRF-Token") or request.form.get("csrf", "")
        if not secrets.compare_digest(sent, session["csrf"]):
            return jsonify(error="Session expired. Refresh the page and try again."), 400
    if g.user is None and request.endpoint not in OPEN_PAGES:
        if request.path.startswith("/api/"):
            return jsonify(error="Please log in first."), 401
        return redirect(url_for("login"))


@app.context_processor
def inject():
    return dict(user=g.get("user"), csrf=session.get("csrf", ""))


def admin_only(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if g.user["role"] != "admin":
            abort(403)
        return view(*args, **kwargs)
    return wrapper


def mine():
    """SQL condition and parameters: admins see every scan, users only their own."""
    return ("1=1", ()) if g.user["role"] == "admin" else ("user_id=?", (g.user["id"],))


def start_session(user_id):
    session.clear()
    session["uid"] = user_id
    session["csrf"] = secrets.token_hex(16)


@app.route("/login", methods=["GET", "POST"])
def login():
    if g.user:
        return redirect("/")
    error = None
    if request.method == "POST":
        row = db().execute("SELECT * FROM users WHERE username=?", (request.form.get("username", "").strip().lower(),)).fetchone()
        if row and check_password_hash(row["password"], request.form.get("password", "")):
            start_session(row["id"])
            return redirect("/")
        error = "Wrong username or password."
    return render_template("login.html", error=error)


@app.route("/register", methods=["GET", "POST"])
def register():
    if g.user:
        return redirect("/")
    error, first = None, db().execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
    if request.method == "POST":
        name, pw = request.form.get("username", "").strip().lower(), request.form.get("password", "")
        if not USERNAME.match(name):
            error = "Username must be 3 to 30 characters: letters, numbers or underscore."
        elif len(pw) < 6:
            error = "Password must be at least 6 characters."
        elif pw != request.form.get("confirm", ""):
            error = "The two passwords do not match."
        elif db().execute("SELECT 1 FROM users WHERE username=?", (name,)).fetchone():
            error = "This username is already taken."
        else:
            cur = db().execute("INSERT INTO users(username,password,role,created) VALUES(?,?,?,?)",
                               (name, generate_password_hash(pw), "admin" if (name == ADMIN_NAME if ADMIN_NAME else first) else "user", datetime.now().strftime("%Y-%m-%d %H:%M")))
            db().commit()
            start_session(cur.lastrowid)
            return redirect("/")
    return render_template("register.html", error=error, first=first and not ADMIN_NAME)


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.get("/admin")
@admin_only
def admin():
    users = db().execute("SELECT u.*, COUNT(s.id) scans FROM users u LEFT JOIN scans s ON s.user_id=u.id GROUP BY u.id ORDER BY u.id").fetchall()
    old = db().execute("SELECT COUNT(*) FROM scans WHERE user_id IS NULL").fetchone()[0]
    return render_template("admin.html", users=users, old=old)


@app.post("/admin/users/<int:uid>/delete")
@admin_only
def delete_user(uid):
    if uid == g.user["id"]:
        return jsonify(error="You cannot delete your own account."), 400
    for row in db().execute("SELECT image FROM scans WHERE user_id=?", (uid,)).fetchall():
        (UPLOADS / row["image"]).unlink(missing_ok=True)
    db().execute("DELETE FROM scans WHERE user_id=?", (uid,))
    db().execute("DELETE FROM users WHERE id=?", (uid,))
    db().commit()
    return ("", 204)


@app.route("/")
def home():
    return render_template("index.html", ready=load_model() is not None)


@app.post("/api/predict")
def predict():
    model = load_model()
    if model is None:
        return jsonify(error="Model not installed. Train it with the notebook and copy the files into the model folder."), 503
    file = request.files.get("image")
    if not file:
        return jsonify(error="Please choose an image."), 400
    try:
        img = ImageOps.exif_transpose(Image.open(file.stream)).convert("RGB")
    except Exception:
        return jsonify(error="This file is not a readable image."), 400
    if not looks_like_plant(img):
        return jsonify(error="No leaf detected. Take a close, clear photo of a cotton or wheat leaf."), 422

    session, labels = model
    crop = request.form.get("crop", "auto")
    if crop not in ("cotton", "wheat"):
        crop = "auto"
    action = rl_agent.choose(db(), crop)
    view = rl_agent.apply(action, img)
    x = prepare(view)
    probs = probabilities(session, x[None])[0]
    if crop in ("cotton", "wheat"):
        probs = probs * np.array([l.startswith(crop + "__") for l in labels])
        if probs.sum() < 1e-6:
            return jsonify(error=f"No {crop} leaf recognised. Check the crop selection."), 422
        probs = probs / probs.sum()
    order = probs.argsort()[::-1][:3]
    best = int(order[0])
    info = info_for(labels[best])
    top3 = [{"name": info_for(labels[i])["name"], "crop": labels[i].split("__")[0], "p": float(probs[i])} for i in order]
    img.thumbnail((800, 800))
    name = uuid.uuid4().hex + ".jpg"
    img.save(UPLOADS / name, "JPEG", quality=88)
    cur = db().execute("INSERT INTO scans(created,image,crop,disease,key,confidence,healthy,top3,user_id) VALUES(?,?,?,?,?,?,?,?,?)",
                       (datetime.now().strftime("%Y-%m-%d %H:%M"), name, info["crop"], info["name"], info["key"],
                        float(probs[best]), int(info["healthy"]), json.dumps(top3), g.user["id"]))
    db().execute("UPDATE scans SET state=?, arm=? WHERE id=?", (crop, action, cur.lastrowid))
    db().commit()
    view.thumbnail((800, 800))
    raw = probabilities(session, x[None])[0][best]
    return jsonify(id=cur.lastrowid, low=bool(probs[best] < MIN_CONFIDENCE), confidence=float(probs[best]), top3=top3, info=info,
                   image=f"/uploads/{name}", heatmap=heatmap(session, x, best, raw, view), view=rl_agent.ACTIONS[action])


@app.post("/api/feedback/<int:scan_id>")
def feedback(scan_id):
    value = (request.get_json(silent=True) or {}).get("correct")
    if not isinstance(value, bool):
        return jsonify(error="Send correct as true or false."), 400
    where, args = mine()
    done = db().execute(f"UPDATE scans SET feedback=? WHERE id=? AND feedback IS NULL AND {where}", (int(value), scan_id, *args)).rowcount
    db().commit()
    return jsonify(saved=bool(done))


@app.get("/agent")
@admin_only
def agent():
    return render_template("agent.html", epsilon=rl_agent.EPSILON,
                           states={s: rl_agent.table(db(), s) for s in ("auto", "cotton", "wheat")})


@app.get("/uploads/<path:name>")
def uploads(name):
    where, args = mine()
    if not db().execute(f"SELECT 1 FROM scans WHERE image=? AND {where}", (name, *args)).fetchone():
        abort(404)
    return send_from_directory(UPLOADS, name)


@app.get("/history")
def history():
    where, args = mine()
    rows = db().execute(f"SELECT s.*, u.username FROM scans s LEFT JOIN users u ON u.id=s.user_id WHERE {where} ORDER BY s.id DESC", args).fetchall()
    return render_template("history.html", scans=rows)


@app.post("/history/<int:scan_id>/delete")
def delete(scan_id):
    where, args = mine()
    row = db().execute(f"SELECT image FROM scans WHERE id=? AND {where}", (scan_id, *args)).fetchone()
    if row:
        (UPLOADS / row["image"]).unlink(missing_ok=True)
        db().execute("DELETE FROM scans WHERE id=?", (scan_id,))
        db().commit()
    return ("", 204)


@app.get("/history.csv")
def export_csv():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "date", "user", "crop", "disease", "confidence"])
    where, args = mine()
    for r in db().execute(f"SELECT s.*, u.username FROM scans s LEFT JOIN users u ON u.id=s.user_id WHERE {where} ORDER BY s.id", args):
        w.writerow([r["id"], r["created"], r["username"] or "", r["crop"], r["disease"], round(r["confidence"], 4)])
    return Response(out.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=scans.csv"})


@app.get("/report/<int:scan_id>")
def report(scan_id):
    where, args = mine()
    row = db().execute(f"SELECT * FROM scans WHERE id=? AND {where}", (scan_id, *args)).fetchone()
    if not row:
        abort(404)
    return render_template("report.html", s=row, info=info_for(row["key"]), top3=json.loads(row["top3"]))


@app.get("/dashboard")
def dashboard():
    where, args = mine()
    q = lambda sql: db().execute(sql.format(w=where), args).fetchall()
    total = q("SELECT COUNT(*) n, COALESCE(SUM(healthy),0) h, COALESCE(AVG(confidence),0) c FROM scans WHERE {w}")[0]
    return render_template("dashboard.html", total=total,
                           crops=q("SELECT crop label, COUNT(*) n FROM scans WHERE {w} GROUP BY crop ORDER BY n DESC"),
                           diseases=q("SELECT disease || ' (' || crop || ')' label, COUNT(*) n FROM scans WHERE {w} GROUP BY key ORDER BY n DESC"),
                           days=q("SELECT substr(created,1,10) label, COUNT(*) n FROM scans WHERE {w} GROUP BY label ORDER BY label DESC LIMIT 14"))


@app.get("/library")
def library():
    model = load_model()
    if model:
        items = [info_for(l) for l in model[1]]
    else:
        items = [dict(v, crop=v.get("crop", "")) for k, v in INFO.items() if k != "unknown"]
    return render_template("library.html", items=items)


@app.get("/model")
def model_page():
    path = MODEL_DIR / "metrics.json"
    return render_template("model.html", m=json.loads(path.read_text()) if path.exists() else None)


@app.get("/model-file/<any('confusion_matrix.png','training_curves.png'):name>")
def model_file(name):
    return send_from_directory(MODEL_DIR, name)


if __name__ == "__main__":
    app.run(debug=False, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)))
