import sqlite3
from datetime import datetime

# Connect or create the database file
connection = sqlite3.connect("pin_measurements.db")

# Create a cursor to execute SQL commands
cursor = connection.cursor()

# ---------- TABLE 1: images_info ----------
cursor.execute("""
CREATE TABLE IF NOT EXISTS images_info (
    image_id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_name TEXT NOT NULL,
    view_type TEXT CHECK(view_type IN ('top', 'bottom', 'side')),
    time_date TEXT
)
""")

# ---------- TABLE 2: pin_measurements ----------
cursor.execute("""
CREATE TABLE IF NOT EXISTS pin_measurements (
    measure_id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER,
    distances TEXT,
    measurements TEXT,
    centroid TEXT,
    remarks TEXT,
    FOREIGN KEY (image_id) REFERENCES images_info(image_id)
)
""")

print("✅ Tables created successfully in 'pin_measurements.db'")

# ---------- Example Data Insertion ----------
# Example image entry
cursor.execute("""
INSERT INTO images_info (image_name, view_type, time_date)
VALUES (?, ?, ?)
""", ("pin_top_view.png", "top", datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

# Get the image_id of the recently inserted image
image_id = cursor.lastrowid

# Example measurement entry
cursor.execute("""
INSERT INTO pin_measurements (image_id, distances, measurements, centroid, remarks)
VALUES (?, ?, ?, ?, ?)
""", (image_id, "13.42 mm", "Height=2.4mm, Width=1.2mm", "(324, 210)", "Top pin detected accurately."))

# Save changes
connection.commit()

# ---------- Display stored data ----------
print("\n📸 Images Info:")
for row in cursor.execute("SELECT * FROM images_info"):
    print(row)

print("\n📏 Pin Measurements:")
for row in cursor.execute("""
SELECT pin_measurements.*, images_info.image_name
FROM pin_measurements
JOIN images_info ON pin_measurements.image_id = images_info.image_id
"""):
    print(row)

connection.close()
print("\n💾 All data saved successfully in pin_measurements.db")
