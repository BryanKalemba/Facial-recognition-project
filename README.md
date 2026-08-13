# Face Recognition Attendance System

A real-time attendance tracker that uses a webcam to recognize known faces and automatically log attendance to a CSV file.

## How It Works

1. Each known person has a reference photo stored in the `images/` folder.
2. On startup, the program converts each reference photo into a **face encoding** — a 128-dimensional numerical representation of that person's facial geometry.
3. The webcam feed is scanned frame by frame. Any face detected is encoded the same way and compared against the stored encodings using face distance (a similarity score).
4. If the closest match is below a set threshold (`0.5`), the face is identified and a green box with their name is drawn. Otherwise, it's labeled "Unknown" with a red box.
5. The first time a known person is recognized on a given day, their name, date, and timestamp are written to `Attendance.csv`. Repeat detections that day are ignored, so one appearance = one log entry.

## Project Structure

```
face_attendance/
├── main.py            # Core application: face database + webcam recognition loop
├── requirements.txt   # Python dependencies
├── images/            # Reference photos, one per person
└── Attendance.csv      # Auto-generated log file (created on first run)
```

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
   `face-recognition` depends on `dlib`, which requires `cmake` to build. Install it first if the install fails:
   ```
   pip install cmake
   ```

2. Add reference photos to `images/`. Each filename (without extension) is used as that person's name, e.g. `images/Bryan.jpg` → logged as "Bryan".

3. Run the program:
   ```
   python main.py
   ```

4. Press `q` to quit the webcam window.

## Notes

- **Recognition threshold**: The `0.5` distance cutoff in `main.py` controls strictness. Lower it for fewer false positives (at the risk of more "Unknown" labels); raise it to be more lenient.
- **Performance**: Each frame is downscaled to 25% before processing to keep detection fast enough for real time.
- **Attendance log**: `Attendance.csv` is created automatically on first run with columns `Name, Date, Time`.

## Built With

- [OpenCV](https://opencv.org/) — video capture and image processing
- [face_recognition](https://github.com/ageitgey/face_recognition) — face detection and encoding (built on dlib)
- NumPy — distance calculations
