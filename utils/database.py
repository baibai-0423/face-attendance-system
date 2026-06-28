import sqlite3
import json
import numpy as np
from datetime import datetime
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATABASE_PATH


class FaceDatabase:
    def __init__(self):
        self.db_path = DATABASE_PATH
        self.init_database()

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def init_database(self):
        conn = self.get_connection()
        cursor = conn.cursor()

        # 人脸信息表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                feature_vector TEXT NOT NULL,
                photo_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # 考勤记录表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                confidence REAL,
                check_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def register_face(self, name, feature_vector, photo_path=None):
        conn = self.get_connection()
        cursor = conn.cursor()

        # 将numpy数组转为JSON字符串存储
        feature_json = json.dumps(feature_vector.tolist())

        cursor.execute(
            "INSERT INTO faces (name, feature_vector, photo_path) VALUES (?, ?, ?)",
            (name, feature_json, photo_path)
        )

        conn.commit()
        face_id = cursor.lastrowid
        conn.close()
        return face_id

    def get_all_faces(self):
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT id, name, feature_vector, photo_path FROM faces")
        rows = cursor.fetchall()

        faces = []
        for row in rows:
            face = {
                'id': row[0],
                'name': row[1],
                'feature_vector': np.array(json.loads(row[2])),
                'photo_path': row[3]
            }
            faces.append(face)

        conn.close()
        return faces

    def delete_face(self, face_id):
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute("DELETE FROM faces WHERE id = ?", (face_id,))
        conn.commit()
        conn.close()

    def record_attendance(self, name, confidence):
        conn = self.get_connection()
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO attendance (name, confidence) VALUES (?, ?)",
            (name, confidence)
        )

        conn.commit()
        conn.close()

    def get_attendance_records(self, date=None):
        conn = self.get_connection()
        cursor = conn.cursor()

        if date:
            cursor.execute(
                "SELECT name, confidence, check_time FROM attendance WHERE DATE(check_time) = ? ORDER BY check_time DESC",
                (date,)
            )
        else:
            cursor.execute(
                "SELECT name, confidence, check_time FROM attendance ORDER BY check_time DESC LIMIT 100"
            )

        rows = cursor.fetchall()

        records = []
        for row in rows:
            records.append({
                'name': row[0],
                'confidence': round(row[1], 4),
                'check_time': row[2]
            })

        conn.close()
        return records

    def get_today_attendance(self):
        today = datetime.now().strftime('%Y-%m-%d')
        return self.get_attendance_records(today)


if __name__ == '__main__':
    db = FaceDatabase()
    print("数据库初始化完成")
    print(f"数据库路径: {DATABASE_PATH}")
