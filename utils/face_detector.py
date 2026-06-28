import cv2
import numpy as np


class FaceDetector:
    def __init__(self):
        # 使用 OpenCV 内置的 Haar 级联分类器做初步检测
        self.haar_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        print("人脸检测器初始化完成")

    def detect(self, image):
        """检测人脸并返回人脸框列表"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 直方图均衡化
        gray = cv2.equalizeHist(gray)

        detections = self.haar_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(80, 80),
            maxSize=(gray.shape[1], gray.shape[0])
        )

        faces = []
        for (x, y, w, h) in detections:
            faces.append({
                'box': (x, y, w, h),
                'confidence': 0.95
            })

        return faces

    def crop_face(self, image, face_info, target_size=(160, 160)):
        """裁剪人脸区域"""
        x, y, w, h = face_info['box']

        # 扩展边距
        margin = int(0.2 * w)
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(image.shape[1], x + w + margin)
        y2 = min(image.shape[0], y + h + margin)

        face_img = image[y1:y2, x1:x2]

        if face_img.size == 0:
            return None

        face_img = cv2.resize(face_img, target_size)
        return face_img


if __name__ == '__main__':
    detector = FaceDetector()
    print("人脸检测器测试完成")
