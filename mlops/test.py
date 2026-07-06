import requests
import numpy as np
from pathlib import Path

# 1. 미학습 실제 데이터 (1월 15일 슬라이스) 직접 로드 또는 폴백 더미 생성
inflow_path = Path("../7-1.NP_array_5T/inflow_3d_20230115.npy")
outflow_path = Path("../7-1.NP_array_5T/outflow_3d_20230115.npy")

if inflow_path.exists() and outflow_path.exists():
    inflow = np.load(inflow_path)
    outflow = np.load(outflow_path)
    
    # 12타임스텝 추출 및 채널 결합 -> (12, 66, 66, 2)
    real_unseen_data = np.stack([inflow[0:12], outflow[0:12]], axis=-1).astype("float32")
    print("성공적으로 실제 미학습 데이터를 로드했습니다.")
else:
    real_unseen_data = np.zeros((12, 66, 66, 2), dtype="float32")
    print("실제 데이터 파일이 없어 더미 데이터(0)를 생성하여 사용합니다.")

# 2. 페이로드 준비 (.tolist()로 변환)
payload = {"data": real_unseen_data.tolist()}

# 3. POST 요청
url = "http://localhost:8080/predict"
print("추론 요청을 전송합니다...")
try:
    response = requests.post(url, json=payload)
    if response.status_code == 200:
        result = response.json()
        prediction = np.array(result["prediction"])
        print(f"추론 성공! 반환된 예측 맵 크기: {prediction.shape}")
        
        non_zero_count = np.count_nonzero(prediction)
        print(f"예측 결과 중 통항 예측(비제로) 격자 수: {non_zero_count}개")
        
        if non_zero_count > 0:
            print("최대 예측 통항량 값 (Inflow, Outflow):", np.max(prediction, axis=(0, 1, 2)))
        else:
            print("예측된 통항량이 모두 0입니다.")
    else:
        print(f"오류 발생 ({response.status_code}): {response.text}")
except Exception as e:
    print(f"서버 연결 실패: {e}")
