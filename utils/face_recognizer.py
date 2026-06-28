import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RECOGNITION_THRESHOLD


class FaceRecognizer:
    def __init__(self, threshold=RECOGNITION_THRESHOLD):
        self.threshold = threshold
        self.registered_faces = []  # 存储 (name, feature_vector) 列表

    def register(self, name, feature_vector):
        self.registered_faces.append({
            'name': name,
            'feature_vector': feature_vector
        })

    def load_from_database(self, faces_data):
        self.registered_faces = []
        for face in faces_data:
            self.registered_faces.append({
                'name': face['name'],
                'feature_vector': face['feature_vector']
            })

    def recognize(self, feature_vector):
        if len(self.registered_faces) == 0:
            return None, 0.0

        # 计算与所有注册人脸的相似度
        similarities = []
        for face in self.registered_faces:
            sim = self._compute_similarity(feature_vector, face['feature_vector'])
            similarities.append({
                'name': face['name'],
                'similarity': sim
            })

        # 找到最相似的人
        best_match = max(similarities, key=lambda x: x['similarity'])

        # 判断是否超过阈值
        if best_match['similarity'] >= self.threshold:
            return best_match['name'], best_match['similarity']
        else:
            return None, best_match['similarity']

    def _compute_similarity(self, vec1, vec2):
        # 余弦相似度
        vec1 = vec1.reshape(1, -1)
        vec2 = vec2.reshape(1, -1)
        sim = cosine_similarity(vec1, vec2)[0][0]
        return float(sim)

    def get_all_registered_names(self):
        return [face['name'] for face in self.registered_faces]

    def clear(self):
        self.registered_faces = []


if __name__ == '__main__':
    recognizer = FaceRecognizer()
    print("人脸识别器初始化完成")

    # 测试
    import numpy as np
    vec1 = np.random.randn(512)
    vec1 = vec1 / np.linalg.norm(vec1)
    vec2 = np.random.randn(512)
    vec2 = vec2 / np.linalg.norm(vec2)

    recognizer.register("张三", vec1)
    name, sim = recognizer.recognize(vec1)
    print(f"识别结果: {name}, 相似度: {sim:.4f}")

    name, sim = recognizer.recognize(vec2)
    print(f"未注册识别: {name}, 相似度: {sim:.4f}")
