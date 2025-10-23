import sqlite3

# Create a new database (or connect if it already exists)
connection = sqlite3.connect("test_database.db")

# Create a cursor to run SQL commands
cursor = connection.cursor()

# Create a sample table
cursor.execute("""
CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    age INTEGER
)
""")

# Insert one record
cursor.execute("INSERT INTO students (name, age) VALUES (?, ?)", ("Tejo", 24))

# Save (commit) the changes
connection.commit()

# Read back the record
cursor.execute("SELECT * FROM students")
print(cursor.fetchall())

# Close the connection
connection.close()

print("✅ SQLite is working fine and test_database.db has been created!")
