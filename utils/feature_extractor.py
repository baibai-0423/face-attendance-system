import cv2
import numpy as np
from deepface import DeepFace
import os


class FeatureExtractor:
    def __init__(self, model_name="Facenet", detector_backend="opencv"):
        self.model_name = model_name
        self.detector_backend = detector_backend
        print(f"特征提取器初始化: 模型={model_name}, 检测器={detector_backend}")

    def extract(self, face_image):
        if face_image is None or face_image.size == 0:
            return None

        try:
            # DeepFace 的 represent 函数直接提取特征
            # 输入 BGR 图像（OpenCV 格式）
            result = DeepFace.represent(
                img_path=face_image,
                model_name=self.model_name,
                detector_backend=self.detector_backend,
                enforce_detection=False  # 如果检测不到人脸也继续
            )

            if result and len(result) > 0:
                feature_vector = np.array(result[0]["embedding"])
                # 归一化
                feature_vector = feature_vector / np.linalg.norm(feature_vector)
                return feature_vector
            else:
                return None

        except Exception as e:
            print(f"特征提取失败: {e}")
            return None


if __name__ == '__main__':
    extractor = FeatureExtractor()
    print("特征提取器初始化完成")

    # 测试
    import numpy as np
    test_img = np.random.randint(0, 255, (160, 160, 3), dtype=np.uint8)
    feature = extractor.extract(test_img)
    if feature is not None:
        print(f"测试特征维度: {len(feature)}")
        print(f"特征范数: {np.linalg.norm(feature):.4f}")
    else:
        print("测试特征提取失败（随机图像无意义，正常）")
