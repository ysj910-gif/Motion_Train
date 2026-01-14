# model.py
import torch
import torch.nn as nn
import config

class PhysicsNet(nn.Module):
    def __init__(self, num_actions):
        super(PhysicsNet, self).__init__()
        
        # 1. 액션 임베딩
        self.action_emb = nn.Embedding(num_actions, 8)
        
        # 2. 입력 차원 계산
        # 물리상태(3) + 환경정보(k * 3) + 액션벡터(8)
        input_dim = 3 + (config.MAX_NEIGHBORS * 3) + 8
        
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 128),  # 정보가 많아졌으므로 뉴런 수 증가
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3) # [예측_vx, 예측_vy, 예측_공중확률]
        )

    def forward(self, state, action):
        # state: [batch, 3 + k*3], action: [batch]
        action_vec = self.action_emb(action) 
        x = torch.cat([state, action_vec], dim=1)
        return self.fc(x)