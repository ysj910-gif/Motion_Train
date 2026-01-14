# config.py

# === 파일 경로 ===
CSV_PATH = "Rocky_Overlook3.csv"
MODEL_SAVE_PATH = "maple_physics_model.pth"
SCALER_SAVE_PATH = "physics_scaler.pkl"

# === 학습 파라미터 ===
EPOCHS = 100        # 물리 법칙은 정교해야 하므로 학습을 좀 더 길게 합니다.
BATCH_SIZE = 64
LEARNING_RATE = 0.001
FPS = 10            # 데이터 수집 당시 FPS (속도 계산용)