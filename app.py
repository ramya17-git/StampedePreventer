from flask import Flask, render_template, Response, request, redirect, session
import cv2
from ultralytics import YOLO
import sqlite3
import bcrypt

app = Flask(__name__)
app.secret_key = "secret123"


# ---------- DATABASE ----------

def init_db():
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT UNIQUE,
        password BLOB,
        role TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()


# ---------- YOLO ----------

model = YOLO("yolov8n.pt")

people_count = 0
status = "SAFE"
monitoring_time = "00:00"

alert_count = 0
session_count = 0

LIMIT = 3


# ---------- DETECT (UPGRADED) ----------

def detect(frame):

    global people_count
    global status
    global alert_count

    people_count = 0

    results = model(frame)

    for r in results:
        for box in r.boxes:

            if int(box.cls[0]) == 0:

                people_count += 1

                x1,y1,x2,y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

    density = people_count / 10

    if people_count >= LIMIT + 2 or density > 0.5:

        status = "DANGER"
        alert_count += 1

    elif people_count >= LIMIT:

        status = "WARNING"

    else:

        status = "SAFE"

    cv2.putText(
        frame,
        f"People:{people_count} Status:{status}",
        (10,30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0),
        2
    )

    return frame


# ---------- CAMERA ----------

def generate_frames():

    global session_count

    cap = cv2.VideoCapture(0)
    session_count += 1

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = detect(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# ---------- HOME ----------

@app.route("/")
def home():
    return render_template("landing.html")


# ---------- REGISTER ----------

@app.route("/register", methods=["GET","POST"])
def register():

    role = request.args.get("role", "user")

    if request.method == "POST":

        name = request.form["name"]
        email = request.form["email"]
        password = request.form["password"]
        role = request.form["role"]

        hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt())

        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO users(name,email,password,role) VALUES(?,?,?,?)",
            (name,email,hashed,role)
        )

        conn.commit()
        conn.close()

        return redirect("/login")

    return render_template("register.html", role=role)


# ---------- LOGIN ----------

@app.route("/login", methods=["GET","POST"])
def login():

    if request.method == "POST":

        email = request.form["email"]
        password = request.form["password"]

        conn = sqlite3.connect("users.db")
        cursor = conn.cursor()

        cursor.execute(
            "SELECT * FROM users WHERE email=?",
            (email,)
        )

        user = cursor.fetchone()
        conn.close()

        if user:

            if bcrypt.checkpw(password.encode(), user[3]):

                session["user"] = user[1]
                session["role"] = user[4]

                if user[4] == "admin":
                    return redirect("/admin")

                elif user[4] == "officer":
                    return redirect("/dashboard")

                else:
                    return redirect("/awareness")

    return render_template("login.html")


# ---------- LOGOUT ----------

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


# ---------- USER ----------

@app.route("/awareness")
def awareness():
    return render_template("awareness.html")


# ---------- DASHBOARD ----------

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# ---------- LIVE ----------

@app.route("/live")
def live():
    return render_template("live.html")


# ---------- ADMIN ----------

@app.route("/admin")
def admin():

    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM users")
    users = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM users WHERE role='officer'")
    officers = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM users WHERE role='admin'")
    admins = cursor.fetchone()[0]

    conn.close()

    return render_template(
        "admin.html",
        users=users,
        officers=officers,
        admins=admins,
        alerts=alert_count,
        sessions=session_count
    )


# ---------- VIDEO ----------

@app.route("/video")
def video():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ---------- UPLOAD PAGE ----------

@app.route("/upload")
def upload_page():
    return render_template("upload.html")


# ---------- SAVE VIDEO ----------

@app.route("/upload", methods=["POST"])
def upload():

    file = request.files["video"]
    file.save("uploaded.mp4")

    return "ok"


# ---------- VIDEO FILE ----------

def generate_video_file():

    global session_count

    cap = cv2.VideoCapture("uploaded.mp4")
    session_count += 1

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = detect(frame)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route("/video_upload")
def video_upload():

    return Response(
        generate_video_file(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# ---------- STATS ----------

@app.route("/stats")
def stats():
    return {
        "people": people_count,
        "status": status,
        "time": monitoring_time
    }


# ---------- UPDATE TIME ----------

@app.route("/update_time", methods=["POST"])
def update_time():

    global monitoring_time

    monitoring_time = request.form["time"]

    return "ok"


# ---------- ANALYSIS ----------

@app.route("/analysis")
def analysis():
    return render_template(
        "analysis.html",
        people=people_count,
        status=status,
        time=monitoring_time
    )


# ---------- RUN ----------

if __name__ == "__main__":
    app.run(debug=True)