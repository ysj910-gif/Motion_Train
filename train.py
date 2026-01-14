# train.py
import os
import glob
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import pandas as pd

# 모듈 임포트
import config
from model import PhysicsNet
from dataset import MultiFilePhysicsDataset

def main():
    # 1. 설정 확인 및 데이터 파일 찾기
    # config.py에 DATA_DIR이 없다면 기본값 사용
    data_dir = getattr(config, 'DATA_DIR', "training_data_v2")
    
    if not os.path.exists(data_dir):
        print(f"오류: 데이터 폴더 '{data_dir}'를 찾을 수 없습니다.")
        return

    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    if not csv_files:
        print(f"오류: '{data_dir}' 폴더에 CSV 파일이 없습니다.")
        return

    print(f"=== 물리 엔진 학습 시작 ===")
    print(f"데이터 폴더: {data_dir}")
    print(f"발견된 파일: {len(csv_files)}개")

    # 2. 액션 통합 및 인코딩
    print("액션 목록 수집 중...")
    all_actions = set()
    for fp in csv_files:
        try:
            df = pd.read_csv(fp)
            all_actions.update(df['actions'].unique())
        except Exception as e:
            print(f"파일 읽기 건너뜀 ({os.path.basename(fp)}): {e}")

    le = LabelEncoder()
    le.fit(list(all_actions))
    print(f"감지된 액션({len(le.classes_)}): {le.classes_}")

    # 3. 데이터셋 생성 (스마트 JSON 매칭 적용됨)
    print("데이터셋 및 지형 정보 로드 중...")
    full_dataset = MultiFilePhysicsDataset(csv_files, le)
    
    if len(full_dataset) == 0:
        print("오류: 유효한 학습 데이터가 없습니다. (CSV/JSON 매칭 확인 필요)")
        return

    # Train/Val 분할 (80:20)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    # 4. 모델 초기화
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"학습 장치: {device}")

    model = PhysicsNet(num_actions=len(le.classes_)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    criterion_mse = nn.MSELoss()
    criterion_bce = nn.BCEWithLogitsLoss()

    # 5. 학습 루프
    best_loss = float('inf')

    print("\n학습 진행 중...")
    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0
        
        for state, action, target in train_loader:
            state, action, target = state.to(device), action.to(device).long(), target.to(device)
            
            optimizer.zero_grad()
            pred = model(state, action)
            
            # Loss: 위치(MSE) + 공중여부(BCE)
            loss = criterion_mse(pred[:, :2], target[:, :2]) + criterion_bce(pred[:, 2], target[:, 2])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        
        # 10 에포크마다 로그 출력
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{config.EPOCHS}] Loss: {avg_loss:.5f}")
            
        # 검증 및 모델 저장
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)

    print(f"\n학습 완료! 모델 저장됨: {config.MODEL_SAVE_PATH}")
    
    # 메타데이터 저장 (추론 시 필요)
    # config에 정의된 SCALER_SAVE_PATH 사용 (없으면 기본값)
    scaler_path = getattr(config, 'SCALER_SAVE_PATH', 'physics_scaler.pkl')
    joblib.dump({'classes': le.classes_}, scaler_path)
    print(f"메타데이터 저장됨: {scaler_path}")

if __name__ == "__main__":
    main()