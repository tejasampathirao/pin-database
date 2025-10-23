import sqlite3
from datetime import datetime

# Connect or create the database file
connection = sqlite3.connect("pin_detection.db")

# Create a cursor to execute SQL commands
cursor = connection.cursor()

# Create the table if it doesn’t already exist
cursor.execute("""
CREATE TABLE IF NOT EXISTS pin_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image TEXT,
    distances TEXT,
    time_date TEXT,
    measurements TEXT,
    centroid TEXT,
    view_top TEXT,
    view_bottom TEXT,
    view_side TEXT
)
""")

# Example detection data (you can replace these with your real results)
data = {
    "image": "top_view_img1.png",
    "distances": "13.42 mm",
    "time_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "measurements": "Height=2.4mm, Width=1.2mm",
    "centroid": "(325, 210)",
    "view_top": "Detected circle with good accuracy",
    "view_bottom": "Bottom circle detected slightly off-center",
    "view_side": "Height detection: 3.1mm"
}

# Insert the data into the table
cursor.execute("""
INSERT INTO pin_data (image, distances, time_date, measurements, centroid, view_top, view_bottom, view_side)
VALUES (:image, :distances, :time_date, :measurements, :centroid, :view_top, :view_bottom, :view_side)
""", data)

# Save changes
connection.commit()

# Confirm and show saved records
cursor.execute("SELECT * FROM pin_data")
rows = cursor.fetchall()

for row in rows:
    print(row)

print("\n✅ Data saved successfully into pin_detection.db")

# Close connection
connection.close()
