import sqlite3

def save_record(length,height,chest,rump,score):

    conn = sqlite3.connect("database/atc.db")

    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS atc_records(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        body_length REAL,
        height_withers REAL,
        chest_width REAL,
        rump_angle REAL,
        atc_score REAL
    )
    """)

    cursor.execute(
        """
        INSERT INTO atc_records
        (body_length,height_withers,chest_width,rump_angle,atc_score)
        VALUES(?,?,?,?,?)
        """,
        (length,height,chest,rump,score)
    )

    conn.commit()