import os
import sys
import io
import base64
import numpy as np
from PIL import Image
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import FACES_DIR
from utils.face_detector import FaceDetector
from utils.feature_extractor import FeatureExtractor
from utils.face_recognizer import FaceRecognizer
from utils.database import FaceDatabase

app = Flask(__name__)
CORS(app)

# 初始化组件
detector = FaceDetector()
extractor = FeatureExtractor()
recognizer = FaceRecognizer()
database = FaceDatabase()

# 启动时加载已注册人脸
print("正在加载已注册人脸...")
faces_data = database.get_all_faces()
recognizer.load_from_database(faces_data)
print(f"已加载 {len(faces_data)} 个人脸")


def decode_image(base64_string):
    """将 base64 字符串解码为图像数组"""
    try:
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]

        img_data = base64.b64decode(base64_string)
        img = Image.open(io.BytesIO(img_data))
        img = np.array(img)

        # 转换为 BGR (OpenCV 格式)
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif len(img.shape) == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

        return img
    except Exception as e:
        print(f"解码图像失败: {e}")
        return None


@app.route('/')
def index():
    return jsonify({
        'status': 'running',
        'service': '人脸识别考勤系统',
        'registered_faces': len(recognizer.registered_faces),
        'endpoints': [
            '/register - 注册人脸',
            '/recognize - 人脸识别',
            '/attendance - 查询考勤记录',
            '/faces - 获取已注册人脸列表'
        ]
    })


@app.route('/register', methods=['POST'])
def register():
    """注册新人脸"""
    try:
        data = request.get_json()
        name = data.get('name', '').strip()
        image_data = data.get('image')

        if not name:
            return jsonify({'success': False, 'message': '姓名不能为空'}), 400

        if not image_data:
            return jsonify({'success': False, 'message': '图像数据不能为空'}), 400

        # 解码图像
        image = decode_image(image_data)
        if image is None:
            return jsonify({'success': False, 'message': '图像解码失败'}), 400

        # 检测人脸
        faces = detector.detect(image)
        if len(faces) == 0:
            return jsonify({'success': False, 'message': '未检测到人脸，请确保正对摄像头、光线充足'}), 400

        if len(faces) > 1:
            return jsonify({'success': False, 'message': '检测到多个人脸，请单独拍摄'}), 400

        # 裁剪人脸
        face_img = detector.crop_face(image, faces[0])
        if face_img is None:
            return jsonify({'success': False, 'message': '人脸裁剪失败'}), 400

        # 使用 DeepFace 提取特征
        feature = extractor.extract(face_img)
        if feature is None:
            return jsonify({'success': False, 'message': '特征提取失败，请重试'}), 400

        # 保存照片
        photo_filename = f"{name}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
        photo_path = os.path.join(FACES_DIR, photo_filename)
        cv2.imwrite(photo_path, face_img)

        # 存入数据库
        face_id = database.register_face(name, feature, photo_path)

        # 更新内存中的人脸库
        recognizer.register(name, feature)

        return jsonify({
            'success': True,
            'message': f'注册成功: {name}',
            'face_id': face_id,
            'photo_path': photo_path
        })

    except Exception as e:
        print(f"注册失败: {e}")
        return jsonify({'success': False, 'message': f'服务器错误: {str(e)}'}), 500


@app.route('/recognize', methods=['POST'])
def recognize():
    """人脸识别"""
    try:
        data = request.get_json()
        image_data = data.get('image')

        if not image_data:
            return jsonify({'success': False, 'message': '图像数据不能为空'}), 400

        # 解码图像
        image = decode_image(image_data)
        if image is None:
            return jsonify({'success': False, 'message': '图像解码失败'}), 400

        # 检测人脸
        faces = detector.detect(image)
        if len(faces) == 0:
            return jsonify({'success': False, 'message': '未检测到人脸'}), 400

        # 取最大的人脸框
        largest_face = max(faces, key=lambda f: f['box'][2] * f['box'][3])

        # 裁剪人脸
        face_img = detector.crop_face(image, largest_face)
        if face_img is None:
            return jsonify({'success': False, 'message': '人脸裁剪失败'}), 400

        # 使用 DeepFace 提取特征
        feature = extractor.extract(face_img)
        if feature is None:
            return jsonify({'success': False, 'message': '特征提取失败'}), 400

        # 识别
        name, confidence = recognizer.recognize(feature)

        if name is not None:
            # 记录考勤
            database.record_attendance(name, confidence)

            return jsonify({
                'success': True,
                'recognized': True,
                'name': name,
                'confidence': round(confidence, 4),
                'message': f'识别成功: {name}'
            })
        else:
            return jsonify({
                'success': True,
                'recognized': False,
                'name': None,
                'confidence': round(confidence, 4),
                'message': '未识别，人脸不在数据库中'
            })

    except Exception as e:
        print(f"识别失败: {e}")
        return jsonify({'success': False, 'message': f'服务器错误: {str(e)}'}), 500


@app.route('/attendance', methods=['GET'])
def get_attendance():
    """获取考勤记录"""
    try:
        date = request.args.get('date')
        records = database.get_attendance_records(date)

        return jsonify({
            'success': True,
            'count': len(records),
            'records': records
        })

    except Exception as e:
        print(f"查询考勤失败: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/faces', methods=['GET'])
def get_faces():
    """获取已注册人脸列表"""
    try:
        faces = database.get_all_faces()

        result = []
        for face in faces:
            result.append({
                'id': face['id'],
                'name': face['name'],
                'photo_path': face['photo_path'],
                'created_at': face.get('created_at', '')
            })

        return jsonify({
            'success': True,
            'count': len(result),
            'faces': result
        })

    except Exception as e:
        print(f"获取人脸列表失败: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/delete_face', methods=['POST'])
def delete_face():
    """删除人脸"""
    try:
        data = request.get_json()
        face_id = data.get('id')

        if not face_id:
            return jsonify({'success': False, 'message': 'ID不能为空'}), 400

        database.delete_face(face_id)

        # 重新加载人脸库
        faces_data = database.get_all_faces()
        recognizer.load_from_database(faces_data)

        return jsonify({
            'success': True,
            'message': '删除成功'
        })

    except Exception as e:
        print(f"删除人脸失败: {e}")
        return jsonify({'success': False, 'message': str(e)}), 500


if __name__ == '__main__':
    import cv2
    print("=" * 50)
    print("人脸识别考勤系统后端服务")
    print("=" * 50)
    print(f"已注册人脸: {len(recognizer.registered_faces)} 人")
    print(f"服务地址: http://localhost:5000")
    print("=" * 50)

    app.run(host='0.0.0.0', port=5000, debug=True)
