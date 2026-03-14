from ultralytics import YOLO
import cv2
from flask import Flask, Response, render_template

app = Flask(__name__)

model = YOLO("yolov8n.pt")

limit = 5

# Camera sources
cameras = {
    "Entrance": 0,
    "MainHall": 0,
    "ExitGate": 0
}

caps = {name: cv2.VideoCapture(src) for name, src in cameras.items()}


def generate_frames(cam_name):

    cap = caps[cam_name]

    while True:

        success, frame = cap.read()

        if not success:
            break

        results = model(frame)

        people_count = 0

        for r in results:
            for box in r.boxes:

                cls = int(box.cls[0])

                if cls == 0:
                    people_count += 1

                    x1,y1,x2,y2 = map(int, box.xyxy[0])

                    cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

                    cv2.putText(frame,"Person",(x1,y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

        cv2.putText(frame,f"{cam_name} Count: {people_count}",
                    (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    3)

        if people_count > limit:
            cv2.putText(frame,"CROWD LIMIT EXCEEDED!",
                        (20,80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0,0,255),
                        3)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def dashboard():
    return render_template("dashboard.html")


@app.route('/video/<cam>')
def video(cam):
    return Response(generate_frames(cam),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=True)