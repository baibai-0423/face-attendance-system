import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 模型路径
MODELS_DIR = os.path.join(BASE_DIR, "models")

# 数据库路径
DATABASE_PATH = os.path.join(BASE_DIR, "database", "face_attendance.db")

# 人脸照片存储路径
FACES_DIR = os.path.join(BASE_DIR, "static", "faces")

# 确保目录存在
for dir_path in [MODELS_DIR, os.path.dirname(DATABASE_PATH), FACES_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 人脸识别阈值（0-1，越大越严格）
RECOGNITION_THRESHOLD = 0.6

# 特征向量维度
FEATURE_DIM = 512

# 人脸检测最小置信度
DETECTION_CONFIDENCE = 0.9

# 摄像头分辨率
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# 服务端口
FLASK_PORT = 5000
STREAMLIT_PORT = 8501
