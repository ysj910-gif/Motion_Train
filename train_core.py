# dataset.py
import numpy as np
import pandas as pd
import torch
import json
import os
import glob
from torch.utils.data import Dataset

# config 값 직접 정의 (모듈 의존성 제거)
MAX_NEIGHBORS = 5

def get_surrounding_platforms(char_x, char_y, platforms, k=5):
    """
    현재 위치 주변의 발판 k개를 찾아 상대 좌표로 반환 (환경 인식 센서)
    """
    if not platforms:
        return np.zeros(k * 3, dtype=np.float32)

    distances = []
    for p in platforms:
        p_center_x = (p['x_start'] + p['x_end']) / 2
        dist = ((char_x - p_center_x)**2 + (char_y - p['y'])**2)**0.5
        distances.append((dist, p))
    
    distances.sort(key=lambda x: x[0])
    nearest = distances[:k]
    
    features = []
    for _, p in nearest:
        rel_x_start = p['x_start'] - char_x
        rel_x_end = p['x_end'] - char_x
        rel_y = p['y'] - char_y 
        features.extend([rel_x_start, rel_x_end, rel_y])
    
    while len(features) < k * 3:
        features.extend([0.0, 0.0, 0.0])
        
    return np.array(features, dtype=np.float32)

class MultiFilePhysicsDataset(Dataset):
    def __init__(self, file_paths, label_encoder):
        self.samples = []
        
        # 1. 폴더 내의 모든 JSON 파일 미리 스캔
        if not file_paths: return
        data_dir = os.path.dirname(file_paths[0])
        all_json_files = glob.glob(os.path.join(data_dir, "*.json"))
        
        print(f"폴더 스캔: JSON 맵 파일 {len(all_json_files)}개 발견")

        for csv_path in file_paths:
            try:
                # 2. 가장 적절한 JSON 파일 찾기 (스마트 매칭)
                platforms = self._find_matching_platforms(csv_path, all_json_files)
                
                if not platforms:
                    print(f"  [경고] 매칭되는 맵 파일(JSON) 없음 -> 건너뜀: {os.path.basename(csv_path)}")
                    continue
                
                # 3. 데이터 로드 및 처리
                df = pd.read_csv(csv_path)
                if len(df) < 2: continue
                
                self._process_single_file(df, platforms, label_encoder)
                
            except Exception as e:
                print(f"  [오류] 파일 처리 실패 ({os.path.basename(csv_path)}): {e}")

        print(f"-> 최종 학습 데이터: {len(self.samples)}개 샘플")

    def _find_matching_platforms(self, csv_path, all_json_files):
        """CSV 파일에 맞는 JSON을 찾아 발판 데이터를 반환하는 로직"""
        csv_name = os.path.basename(csv_path)
        csv_base = os.path.splitext(csv_name)[0]
        
        # Case 1: 폴더에 JSON이 하나밖에 없으면 무조건 그걸 사용
        if len(all_json_files) == 1:
            return self._load_json(all_json_files[0])

        # Case 2: 이름이 완전히 같은 JSON 찾기
        target_exact = os.path.join(os.path.dirname(csv_path), csv_base + ".json")
        # 경로 통일을 위해 절대경로 변환 후 비교하거나 파일명만 비교
        json_filenames = [os.path.basename(f) for f in all_json_files]
        if (csv_base + ".json") in json_filenames:
             return self._load_json(target_exact)

        # Case 3: CSV 이름에 맵 이름이 포함된 경우 (Prefix 매칭)
        for json_path in all_json_files:
            json_name = os.path.basename(json_path)
            json_base = os.path.splitext(json_name)[0]
            if json_base in csv_name: 
                return self._load_json(json_path)

        return [] # 못 찾음

    def _load_json(self, path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f).get('platforms', [])
        except:
            return []

    def _process_single_file(self, df, platforms, label_encoder):
        coords_x = df['char_x'].values.astype(np.float32)
        coords_y = df['char_y'].values.astype(np.float32)
        plat_ids = df['platform_id'].values
        
        try:
            actions = label_encoder.transform(df['actions'])
        except:
            return 

        for i in range(1, len(df) - 1):
            curr_vx = coords_x[i] - coords_x[i-1]
            curr_vy = coords_y[i] - coords_y[i-1]
            is_air = 1.0 if plat_ids[i] == -1 else 0.0
            
            # 환경 정보 (찾은 platforms 사용)
            env_features = get_surrounding_platforms(coords_x[i], coords_y[i], platforms, k=MAX_NEIGHBORS)
            action = actions[i]
            
            state_vector = np.concatenate(([curr_vx, curr_vy, is_air], env_features))
            
            next_vx = coords_x[i+1] - coords_x[i]
            next_vy = coords_y[i+1] - coords_y[i]
            next_is_air = 1.0 if plat_ids[i+1] == -1 else 0.0
            
            target_vector = np.array([next_vx, next_vy, next_is_air], dtype=np.float32)
            self.samples.append((state_vector, action, target_vector))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]