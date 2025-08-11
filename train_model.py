#!/usr/bin/env python3
"""
향수 추천 모델을 미리 훈련시키는 스크립트
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'backend'))

from app.models.recommendation_model import PerfumeRecommendationModel

def main():
    print("향수 추천 모델 훈련을 시작합니다...")
    
    # 모델 인스턴스 생성
    model = PerfumeRecommendationModel()
    
    # 모델 훈련
    model.train()

    print("실제 모델 저장 경로:", model.dl_model_filepath)
    print("실제 파라미터 저장 경로:", model.dl_model_params_filepath)
    import os
    print("모델 파일 존재 여부:", os.path.exists(model.dl_model_filepath))
    
    print("모델 훈련이 완료되었습니다!")

if __name__ == "__main__":
    main() 