import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np

# YOLOモデルのロード
model = YOLO('yolov8n.pt') 

def get_angle(points):
    """ボールの頂点以降の下降軌道（直近30フレーム）のみを使用して角度を計算"""
    if len(points) < 10: 
        return None
    
    # y座標のリストを作成 (OpenCVは上がy=0なので、yが最小の地点が頂点)
    y_coords = [p[1] for p in points]
    
    # y座標が最小となるインデックス（頂点）を探す
    min_y_idx = np.argmin(y_coords)
    
    # 頂点以降のデータのみを抽出
    descending_points = points[min_y_idx:]
    
    # 頂点からリングに落ちるまでの軌道のうち、直近の30点に絞る
    # これにより、リング直前の最も重要な角度を抽出します
    target_points = descending_points[-30:]
    
    if len(target_points) < 5:
        return None

    pts = np.array(target_points, dtype=np.float32)
    # 直線を計算
    line = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
    
    vx = float(line[0][0])
    vy = float(line[1][0])
    
    # 角度計算: 
    # arctan2(y, x) で角度を算出。
    # 垂直方向(vy)と水平方向(vx)から角度を導出します。
    angle = np.degrees(np.arctan2(abs(vy), abs(vx)))
    
    return angle

st.title("🏀 バスケ・シュート入射角解析アプリ")
st.write("※カメラをリングの真横に固定して撮影した動画が最も正確です。")

uploaded_file = st.file_uploader("動画をアップロードしてください", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    # 一時ファイルとして保存
    with open("temp_video.mp4", "wb") as f:
        f.write(uploaded_file.read())
    
    st.video(uploaded_file)
    
    if st.button("解析を開始する"):
        cap = cv2.VideoCapture("temp_video.mp4")
        ball_positions = []
        
        with st.spinner("動画からボールの軌道を解析中..."):
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: 
                    break
                
                # ボールを検出 (クラスID 32: sports ball)
                results = model(frame, classes=[32], verbose=False)
                
                for r in results:
                    for box in r.boxes:
                        # バウンディングボックスの中心座標を取得
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        ball_positions.append([(x1 + x2) / 2, (y1 + y2) / 2])
            
            cap.release()
        
        # 角度計算の実行
        angle = get_angle(ball_positions)
        
        if angle is not None:
            st.subheader(f"解析結果: {angle:.1f}度")
            
            # アドバイスロジック
            ideal = 47.0
            diff = abs(ideal - angle)
            
            if diff <= 5:
                st.success("素晴らしい入射角です！理想的な放物線を描けています。")
            elif angle < 42:
                st.warning("弾道が低いです。もう少し山なりに、高く放つことを意識しましょう。")
            else:
                st.info("弾道が高すぎます。もう少し力加減を抑えて、直線的に狙ってみましょう。")
        else:
            st.error("ボールの軌道を正しく検出できませんでした。")
            st.write("ヒント: ボールがはっきり映っているか確認してください。")
