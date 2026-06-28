# 人脸识别考勤系统

基于人脸特征提取的智能考勤系统，支持人脸注册、实时打卡、考勤记录查询等功能。

## 功能特性

- **人脸注册**：通过摄像头拍照或上传照片注册人脸
- **实时打卡**：对准摄像头自动识别身份并记录考勤
- **考勤记录**：查看历史打卡记录，支持按日期筛选
- **人脸管理**：查看已注册人员列表，支持删除

## 技术架构

- **人脸检测**：OpenCV Haar/DNN 级联分类器
- **特征提取**：LBP + 颜色直方图 + HOG + 灰度统计的多维特征组合
- **相似度比对**：余弦相似度
- **后端服务**：Flask 提供 API 接口
- **前端界面**：Streamlit 构建交互界面
- **数据库**：SQLite 存储人脸特征和考勤记录

## 项目结构

```
face_attendance_system/
├── app.py                    # Flask 后端服务
├── app_streamlit.py          # Streamlit 前端界面
├── config.py                 # 配置文件
├── requirements.txt          # 依赖列表
├── models/                   # 预训练模型（可选）
├── database/                 # 数据库文件
├── static/faces/             # 人脸照片存储
├── utils/
│   ├── face_detector.py      # 人脸检测模块
│   ├── feature_extractor.py  # 特征提取模块
│   ├── face_recognizer.py    # 人脸识别比对模块
│   └── database.py           # 数据库操作模块
├── README.md                 # 项目说明
└── report.md                 # 项目报告
```

## 安装与运行

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动后端服务

```bash
python app.py
```

后端服务将在 http://localhost:5000 运行。

### 3. 启动前端界面（新终端窗口）

```bash
streamlit run app_streamlit.py
```

前端界面将在 http://localhost:8501 打开。

### 4. 使用系统

1. 打开浏览器访问 http://localhost:8501
2. 进入"人脸注册"页面，输入姓名并拍照注册
3. 进入"实时打卡"页面，对准摄像头进行打卡
4. 进入"考勤记录"页面查看打卡历史

## 演示视频

[点击观看演示视频]链接:https://pan.baidu.com/s/1KSDrnyd6kC7p8tkKAhl_5g 
提取码:l04h(视频链接)

## 注意事项

- 首次使用前需先注册人脸
- 确保光线充足，正对摄像头
- 后端服务必须先启动，前端才能正常工作
- 人脸照片保存在 static/faces/ 目录下

## 局限与改进方向

- 当前使用轻量级特征提取，复杂场景下精度有限
- 未来可接入深度学习预训练模型（如 FaceNet、ArcFace）提升精度
- 可增加活体检测功能，防止照片攻击
- 支持更多人同时识别

## 参考与致谢

- OpenCV 计算机视觉库
- Scikit-learn 机器学习库
- Flask Web 框架
- Streamlit 前端框架
