import os
import streamlit as st
import requests
import cv2
import numpy as np
from PIL import Image
import io
import base64
from datetime import datetime

# 配置页面
st.set_page_config(
    page_title="人脸识别考勤系统",
    page_icon="👤",
    layout="wide"
)

# 后端服务地址
API_URL = "http://localhost:5000"


def image_to_base64(image):
    """将图像转为 base64 字符串"""
    if isinstance(image, np.ndarray):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)
    else:
        pil_img = image

    buffered = io.BytesIO()
    pil_img.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/jpeg;base64,{img_str}"


def check_backend():
    """检查后端服务是否运行"""
    try:
        response = requests.get(API_URL, timeout=2)
        return response.status_code == 200
    except:
        return False


# 侧边栏
with st.sidebar:
    st.title("📋 导航")

    backend_ok = check_backend()
    if backend_ok:
        st.success("✅ 后端服务已连接")
    else:
        st.error("❌ 后端服务未启动")
        st.info("请先运行: python app.py")

    st.markdown("---")

    page = st.radio(
        "选择功能",
        ["🏠 首页", "📝 人脸注册", "📸 实时打卡", "📊 考勤记录", "👥 人脸管理"]
    )

    st.markdown("---")
    st.markdown("### 系统信息")
    st.markdown("- 版本: 1.0")
    st.markdown("- 模型: DeepFace FaceNet")
    st.markdown("- 数据库: SQLite")


# 首页
if page == "🏠 首页":
    st.title("👤 人脸识别考勤系统")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("已注册人脸", "查看管理页")
    with col2:
        st.metric("今日打卡", "查看记录页")
    with col3:
        st.metric("系统状态", "运行中" if backend_ok else "未连接")

    st.markdown("---")

    st.markdown("### 功能介绍")
    st.markdown("**1. 人脸注册** - 输入姓名，通过摄像头拍照注册")
    st.markdown("**2. 实时打卡** - 对准摄像头，自动识别身份并记录考勤")
    st.markdown("**3. 考勤记录** - 查看历史打卡记录")
    st.markdown("**4. 人脸管理** - 查看和删除已注册人员")

    st.info("💡 提示：首次使用请先注册人脸，然后才能进行打卡识别")


# 人脸注册
elif page == "📝 人脸注册":
    st.header("📝 人脸注册")

    if not backend_ok:
        st.error("后端服务未启动，请先运行 python app.py")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("拍照")

        camera_image = st.camera_input("请对准摄像头")
        uploaded_file = st.file_uploader("或上传照片", type=['jpg', 'jpeg', 'png'])

        image = None
        if camera_image is not None:
            image = Image.open(camera_image)
            st.image(image, caption="摄像头捕获")
        elif uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="上传照片")

    with col2:
        st.subheader("填写信息")

        name = st.text_input("姓名", placeholder="请输入姓名")

        if st.button("🚀 注册人脸", disabled=(image is None or not name)):
            if not name.strip():
                st.error("请输入姓名")
            elif image is None:
                st.error("请先拍照或上传照片")
            else:
                with st.spinner("正在处理..."):
                    img_base64 = image_to_base64(image)

                    response = requests.post(
                        f"{API_URL}/register",
                        json={"name": name.strip(), "image": img_base64}
                    )

                    result = response.json()

                    if result.get('success'):
                        st.success(f"✅ {result['message']}")
                        st.balloons()
                    else:
                        st.error(f"❌ {result.get('message', '注册失败')}")


# 实时打卡
elif page == "📸 实时打卡":
    st.header("📸 实时打卡")

    if not backend_ok:
        st.error("后端服务未启动，请先运行 python app.py")
        st.stop()

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("摄像头")

        camera_image = st.camera_input("请对准摄像头进行打卡")

        if camera_image is not None:
            image = Image.open(camera_image)
            st.image(image, caption="打卡照片")

    with col2:
        st.subheader("识别结果")

        if camera_image is not None and st.button("🔍 开始识别"):
            with st.spinner("正在识别..."):
                img_base64 = image_to_base64(image)

                response = requests.post(
                    f"{API_URL}/recognize",
                    json={"image": img_base64}
                )

                result = response.json()

                if result.get('success'):
                    if result.get('recognized'):
                        st.success(f"✅ 识别成功")
                        st.write(f"**姓名:** {result['name']}")
                        st.write(f"**置信度:** {result['confidence']}")
                        st.write(f"**时间:** {datetime.now().strftime('%H:%M:%S')}")
                    else:
                        st.error(f"❌ 未识别")
                        st.write("人脸不在数据库中")
                        st.write(f"**置信度:** {result['confidence']}")
                else:
                    st.error(f"识别失败: {result.get('message', '未知错误')}")


# 考勤记录
elif page == "📊 考勤记录":
    st.header("📊 考勤记录")

    if not backend_ok:
        st.error("后端服务未启动，请先运行 python app.py")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        selected_date = st.date_input("选择日期", datetime.now())
    with col2:
        st.write("")
        st.write("")
        if st.button("🔄 刷新数据"):
            st.rerun()

    with st.spinner("加载中..."):
        date_str = selected_date.strftime('%Y-%m-%d')
        response = requests.get(f"{API_URL}/attendance", params={"date": date_str})

        if response.status_code == 200:
            result = response.json()
            records = result.get('records', [])

            st.metric("打卡人数", len(records))

            if records:
                import pandas as pd
                df = pd.DataFrame(records)
                df.columns = ['姓名', '置信度', '打卡时间']
                st.dataframe(df, use_container_width=True)
            else:
                st.info("该日期暂无打卡记录")
        else:
            st.error("获取记录失败")


# 人脸管理
elif page == "👥 人脸管理":
    st.header("👥 人脸管理")

    if not backend_ok:
        st.error("后端服务未启动，请先运行 python app.py")
        st.stop()

    with st.spinner("加载中..."):
        response = requests.get(f"{API_URL}/faces")

        if response.status_code == 200:
            result = response.json()
            faces = result.get('faces', [])

            st.metric("已注册人数", len(faces))

            if faces:
                for face in faces:
                    col1, col2, col3 = st.columns([2, 1, 1])
                    with col1:
                        st.write(f"**{face['name']}**")
                        st.caption(f"ID: {face['id']}")
                    with col2:
                        if face['photo_path'] and os.path.exists(face['photo_path']):
                            st.image(face['photo_path'], width=100)
                    with col3:
                        if st.button("🗑️ 删除", key=f"del_{face['id']}"):
                            del_response = requests.post(
                                f"{API_URL}/delete_face",
                                json={"id": face['id']}
                            )
                            if del_response.json().get('success'):
                                st.success("删除成功")
                                st.rerun()
                            else:
                                st.error("删除失败")
            else:
                st.info("暂无注册人脸，请先注册")
        else:
            st.error("获取人脸列表失败")


st.markdown("---")
st.markdown("<center>人脸识别考勤系统 | 期末项目</center>", unsafe_allow_html=True)
