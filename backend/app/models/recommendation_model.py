import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MultiLabelBinarizer
from sklearn.model_selection import train_test_split
import joblib
import os
from typing import List, Dict
from datetime import datetime, timedelta
import torch
import torch.nn as nn
import torch.optim as optim

class PerfumeRecommendationModel:
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.mlb = MultiLabelBinarizer()  # 멀티라벨 바이너리 인코더
        self.is_trained = False
        self.last_retrain_date = None
        self.onehot_columns = {}  # One-hot 인코딩 컬럼 정보 저장 {'feature': [col1, col2...]}
        self.training_columns = [] # 훈련 시점의 최종 컬럼 순서 저장
        self.continuous_cols = [] # 연속형 변수 컬럼 저장
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
        self.dl_model_filepath = os.path.join(project_root, "ml_models", "perfume_recommendation_multilabel_dl.pt")
        self.dl_model_params_filepath = os.path.join(project_root, "ml_models", "perfume_recommendation_multilabel_dl_params.pkl")

    class MLP(nn.Module):
        def __init__(self, input_dim, output_dim, dropout_p=0.4):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout_p),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Dropout(dropout_p),
                nn.Linear(256, 256), 
                nn.ReLU(),
                nn.Dropout(dropout_p),
                nn.Linear(256, 256), # 은닉층 추가
                nn.ReLU(),
                nn.Dropout(dropout_p),
                nn.Linear(256, output_dim) # 최종 출력층
            )
        def forward(self, x):
            return self.net(x)

    def get_feedback_weight(self, is_liked: bool, days_old: int) -> float:
        base_weight = 2.0 if is_liked else 1.0
        time_decay = max(0.1, 1.0 - (days_old / 365))
        return base_weight * time_decay

    def prepare_feedback_data(self, db_session) -> pd.DataFrame:
        # User 모델을 import하여 실제 사용자 정보를 가져옵니다 (DB 스키마에 User 테이블이 있다고 가정).
        from backend.app.database import Recommendation, Perfume, User
        feedback_records = db_session.query(Recommendation).filter(
            Recommendation.is_liked.isnot(None)
        ).all()
        feedback_data = []
        for record in feedback_records:
            perfume = db_session.query(Perfume).filter(Perfume.id == record.perfume_id).first()
            # 피드백을 남긴 실제 사용자 정보를 조회합니다.
            user = db_session.query(User).filter(User.id == record.user_id).first() if record.user_id else None

            if not perfume:
                continue

            # 실제 사용자 정보가 있으면 사용하고, 없으면 합리적인 기본값을 사용합니다.
            # 컬럼명을 'mbti', 'purpose' 등으로 최신 스키마에 맞춥니다.
            days_old = (datetime.utcnow() - record.created_at).days
            weight = self.get_feedback_weight(record.is_liked, days_old)
            if record.is_liked:
                feedback_data.append({
                    'age': user.age if user and hasattr(user, 'age') and user.age else 30,
                    'gender': user.gender if user and hasattr(user, 'gender') and user.gender else 'F',
                    'mbti': user.mbti if user and hasattr(user, 'mbti') and user.mbti else 'unknown',
                    'purpose': 'self_satisfaction', # 피드백 데이터는 목적 추론이 어려우므로 기본값 설정
                    'fashionstyle': 'casual',       # 피드백 데이터는 스타일 추론이 어려우므로 기본값 설정
                    'prefercolor': 'unknown',       # 피드백 데이터는 색상 추론이 어려우므로 기본값 설정
                    'perfume_category': [perfume.category],
                    'weight': weight,
                    'source': 'feedback'
                })
        return pd.DataFrame(feedback_data)

    def prepare_enhanced_training_data(self, db_session=None) -> tuple:
        excel_df = self.load_excel_data()
        if excel_df is not None and not excel_df.empty:
            excel_df['weight'] = 1.0
            excel_df['source'] = 'excel'
            print(f"엑셀 데이터 로드: {len(excel_df)}개")
        else:
            print("엑셀 데이터가 없으므로 빈 데이터프레임 반환")
            return pd.DataFrame(), pd.Series(dtype=object), np.array([])
        feedback_df = pd.DataFrame()
        if db_session:
            try:
                feedback_df = self.prepare_feedback_data(db_session)
            except Exception as e:
                print(f"피드백 데이터 로드 실패: {e}")
        if not feedback_df.empty:
            combined_df = pd.concat([excel_df, feedback_df], ignore_index=True)
            print(f"훈련 데이터: 엑셀 {len(excel_df)}개, 피드백 {len(feedback_df)}개")
        else:
            combined_df = excel_df
            print(f"훈련 데이터: 엑셀 {len(excel_df)}개")
        features = ['age', 'gender', 'mbti', 'purpose', 'fashionstyle', 'prefercolor']
        X = combined_df[features]
        y = combined_df['perfume_category']
        weights = combined_df['weight'].values
        return X, y, weights

    def load_excel_data(self) -> pd.DataFrame:
        try:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
            excel_filepath = os.path.join(project_root, "excel_data", "merged_pickple_remember.xlsx")
            if not os.path.exists(excel_filepath):
                print(f"엑셀 파일을 찾을 수 없습니다: {excel_filepath}")
                return None
            df = pd.read_excel(excel_filepath)
            print(f"엑셀 데이터 로드 완료: {len(df)}행, {len(df.columns)}열")
            # 중복을 제거하고 명확하게 컬럼명을 매핑합니다.
            column_mapping = {
                'age_group': 'age_group',
                'gender': 'gender',
                'style': 'fashionstyle',
                'color': 'prefercolor',
                'purpose': 'purpose',
                'mbti': 'mbti',
                'preferred_Note': 'perfume_category'
            }
            df = df.rename(columns=column_mapping)
            def age_group_to_int(age_group):
                if isinstance(age_group, str) and age_group.endswith('s'):
                    try:
                        return int(age_group[:-1]) + 5
                    except:
                        return None
                return None
            df['age'] = df['age_group'].apply(age_group_to_int)
            df['perfume_category'] = df['perfume_category'].apply(self.simplify_perfume_category_list)
            required_columns = ['age', 'gender', 'mbti', 'purpose', 'fashionstyle', 'prefercolor', 'perfume_category']
            df = df[required_columns]
            df['age'] = pd.to_numeric(df['age'], errors='coerce')
            df['mbti'] = df['mbti'].fillna('unknown')
            df['mbti'] = df['mbti'].replace('', 'unknown')
            non_mbti_cols = [col for col in required_columns if col != 'mbti']
            df = df.dropna(subset=non_mbti_cols)
            # 향수 카테고리가 없는 샘플(유효한 라벨이 없는 데이터)은 제외
            df = df[df['perfume_category'].apply(lambda x: len(x) > 0)]
            print(f"전처리 및 필터링 완료: {len(df)}행")
            return df
        except Exception as e:
            print(f"엑셀 데이터 로드 실패: {e}")
            return None

    def preprocess_input(self, input_dict):
        gender_map = {'여': 'F', '여성': 'F', '남': 'M', '남성': 'M', 'F': 'F', 'M': 'M', 'female': 'F', 'male': 'M', 'unisex': 'unisex'}
        purpose_map = {
            '자기만족': 'self_satisfaction', 'good_impression': 'good_impression', 'special_event': 'special_event',
            'date_or_social': 'date_or_social', 'formal_occasion': 'formal_occasion'
        }
        fashionstyle_map = {
            '캐주얼': 'casual', 'casual': 'casual', 'minimal': 'minimal', 'simple': 'simple',
            'street': 'street', 'modern': 'modern', 'chic': 'chic', 'sports': 'sports'
        }
        color_map = {
            '흰색': 'white', '화이트': 'white', 'white': 'white',
            '검정색': 'black', '블랙': 'black', 'black': 'black',
            '회색': 'gray', '그레이': 'gray', 'gray': 'gray',
            '빨간색': 'red', '레드': 'red', 'red': 'red',
            '파란색': 'blue', '블루': 'blue', 'blue': 'blue',
            '노란색': 'yellow', '옐로우': 'yellow', 'yellow': 'yellow',
            '초록색': 'green', '그린': 'green', 'green': 'green',
            '분홍색': 'pink', '핑크': 'pink', 'pink': 'pink',
            '보라색': 'purple', '퍼플': 'purple', 'purple': 'purple',
            '주황색': 'orange', '오렌지': 'orange', 'orange': 'orange',
            '갈색': 'brown', '브라운': 'brown', 'brown': 'brown',
            '베이지': 'beige', 'beige': 'beige',
            '네이비': 'navy', 'navy': 'navy',
            '카키': 'khaki', 'khaki': 'khaki',
            '실버': 'silver', 'silver': 'silver',
            '골드': 'gold', 'gold': 'gold',
        }
        def normalize_color(val):
            if not isinstance(val, str):
                return 'unknown'
            translated_colors = []
            for color in val.split(','):
                clean_color = color.strip().lower()
                translated_colors.append(color_map.get(clean_color, clean_color))
            # 유효한 색상들을 중복 제거하고 정렬하여 리스트로 반환
            unique_colors = sorted(list(set(filter(None, translated_colors))))
            return unique_colors
            
        norm = dict(input_dict)
        norm['gender'] = gender_map.get(str(norm.get('gender', '')).strip(), 'F')
        norm['purpose'] = purpose_map.get(str(norm.get('purpose', '')).strip(), 'good_impression')
        norm['fashionstyle'] = fashionstyle_map.get(str(norm.get('fashionstyle', '')).strip(), 'casual')
        norm['prefercolor'] = ','.join(normalize_color(norm.get('prefercolor', ''))) # get_dummies를 위해 문자열로 다시 결합
        return norm

    def train(self, db_session=None, force_retrain=False):
        if not force_retrain and self.should_retrain():
            print("재훈련이 필요하지 않습니다.")
            return

        # --- 결과 재현성을 위한 랜덤 시드 고정 ---
        seed_value = 42
        import random
        random.seed(seed_value)
        np.random.seed(seed_value)
        torch.manual_seed(seed_value)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_value)
        # --- 시드 고정 종료 ---

        X, y, weights = self.prepare_enhanced_training_data(db_session)
        print("[DEBUG] X shape:", X.shape)
        print("[DEBUG] X columns:", X.columns.tolist())
        print("[DEBUG] y shape:", y.shape)
        print("[DEBUG] X head:\n", X.head())

        # # --- 특성 공학: MBTI 분해 (임시 비활성화) ---
        # if 'mbti' in X.columns:
        #     print("[INFO] MBTI 특성 공학 적용...")
        #     mbti_pattern = r'^[EI][SN][TF][JP]$'
        #     valid_mbti_mask = X['mbti'].str.upper().str.match(mbti_pattern, na=False)
            
        #     # 각 차원별로 분리하고, 유효하지 않은 MBTI는 'U' (Unknown)으로 처리
        #     X['mbti_ie'] = 'U'
        #     X.loc[valid_mbti_mask, 'mbti_ie'] = X.loc[valid_mbti_mask, 'mbti'].str[0]
        #     X['mbti_sn'] = 'U'
        #     X.loc[valid_mbti_mask, 'mbti_sn'] = X.loc[valid_mbti_mask, 'mbti'].str[1]
        #     X['mbti_tf'] = 'U'
        #     X.loc[valid_mbti_mask, 'mbti_tf'] = X.loc[valid_mbti_mask, 'mbti'].str[2]
        #     X['mbti_jp'] = 'U'
        #     X.loc[valid_mbti_mask, 'mbti_jp'] = X.loc[valid_mbti_mask, 'mbti'].str[3]
            
        #     X = X.drop('mbti', axis=1)
        #     print("[DEBUG] MBTI 분해 후 X columns:", X.columns.tolist())
        # # --- 특성 공학 종료 ---

        # 제안하신 get_dummies (원-핫 인코딩) 방식 적용
        self.onehot_columns = {}
        cols_to_onehot = ['prefercolor'] # 'fashionstyle' 등 다른 다중선택 컬럼도 추가 가능
        for col in cols_to_onehot:
            if col in X.columns:
                X[col] = X[col].astype(str).fillna('')
                dummies = X[col].str.get_dummies(sep=',').add_prefix(f"{col}_")
                self.onehot_columns[col] = dummies.columns.tolist()
                X = pd.concat([X.drop(col, axis=1), dummies], axis=1)

        # 나머지 범주형 컬럼은 Label Encoding 적용
        self.label_encoders = {}
        cols_to_label_encode = X.select_dtypes(include=['object']).columns
        for column in cols_to_label_encode:
            le = LabelEncoder()
            X[column] = X[column].fillna('')
            X[column] = le.fit_transform(X[column])
            self.label_encoders[column] = le

        self.training_columns = X.columns.tolist() # 최종 컬럼 순서 저장

        # --- 선택적 스케일링 적용 ---
        # 1. 연속형/범주형 컬럼 분리
        self.continuous_cols = ['age']
        X_continuous_df = X[self.continuous_cols]
        X_categorical_df = X.drop(columns=self.continuous_cols)

        # 2. 연속형 컬럼에만 StandardScaler 적용
        self.scaler = StandardScaler()
        X_continuous_scaled = self.scaler.fit_transform(X_continuous_df)

        # 3. 스케일링된 연속형 데이터와 범주형 데이터를 다시 결합
        X_scaled = np.hstack((X_continuous_scaled, X_categorical_df.values))
        
        # 최종 컬럼 순서를 다시 정의 (스케일링 후 순서가 중요)
        self.training_columns = self.continuous_cols + X_categorical_df.columns.tolist()
        # --- 스케일링 종료 ---

        y_bin = self.mlb.fit_transform(y)
        from sklearn.model_selection import train_test_split
        # 피드백 데이터가 없을 경우 weights는 모두 1이므로, 훈련 가중치는 사용하지 않음.
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_bin, test_size=0.2, random_state=42
        )

        # 클래스 불균형 처리를 위한 가중치 계산 (성능 향상에 도움)
        num_samples = len(y_train)
        num_positives = y_train.sum(axis=0)
        num_negatives = num_samples - num_positives
        # 0으로 나누는 것을 방지하기 위해 작은 값(epsilon)을 더함
        pos_weight = num_negatives / (num_positives + 1e-6)
        pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32)

        print("[INFO] PyTorch 딥러닝 모델로 학습합니다.")
        input_dim = X_train.shape[1]
        output_dim = y_bin.shape[1]
        model = self.MLP(input_dim, output_dim, dropout_p=0.4)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        y_test_tensor = torch.tensor(y_test, dtype=torch.float32).to(device)
        pos_weight_tensor = pos_weight_tensor.to(device)

        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        
        # --- 학습률 스케줄러 및 조기 종료 설정 ---
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=3)
        patience = 7  # 7 에포크 동안 검증 손실이 개선되지 않으면 중단
        best_val_loss = float('inf')
        epochs_no_improve = 0
        best_model_state = None
        # --- 설정 종료 ---

        epochs = 30
        batch_size = 64
        for epoch in range(epochs):
            model.train()
            permutation = torch.randperm(X_train_tensor.size(0))
            for i in range(0, X_train_tensor.size(0), batch_size):
                indices = permutation[i:i+batch_size]
                batch_x, batch_y = X_train_tensor[indices], y_train_tensor[indices]
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_outputs = model(X_test_tensor)
                val_loss = criterion(val_outputs, y_test_tensor).item()
                print(f"Epoch {epoch+1}/{epochs}, Validation Loss: {val_loss:.4f}")
                
                scheduler.step(val_loss) # 스케줄러에 현재 검증 손실 전달

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    epochs_no_improve = 0
                    best_model_state = model.state_dict()
                else:
                    epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"\n[INFO] Early stopping triggered after {epoch+1} epochs.")
                    model.load_state_dict(best_model_state)
                    break
        # --- 모델 평가 로직 추가 ---
        print("\n[INFO] 모델 평가를 시작합니다...")
        model.eval()
        with torch.no_grad():
            y_pred_logits = model(X_test_tensor)
            y_pred_probs = torch.sigmoid(y_pred_logits)
            y_pred_bin = (y_pred_probs > 0.5).cpu().numpy()

        y_true_bin = y_test

        from sklearn.metrics import classification_report, hamming_loss, accuracy_score, f1_score, jaccard_score

        exact_match_accuracy = accuracy_score(y_true_bin, y_pred_bin)
        hamming_loss_val = hamming_loss(y_true_bin, y_pred_bin)
        micro_f1 = f1_score(y_true_bin, y_pred_bin, average='micro', zero_division=0)
        macro_f1 = f1_score(y_true_bin, y_pred_bin, average='macro', zero_division=0)
        jaccard_samples = jaccard_score(y_true_bin, y_pred_bin, average='samples', zero_division=0)

        print("\n" + "="*20 + " Model Evaluation " + "="*20)
        print(f"Exact Match Accuracy: {exact_match_accuracy:.3f}")
        print(f"Hamming Loss: {hamming_loss_val:.3f}")
        print(f"Micro-averaged F1 Score: {micro_f1:.3f}")
        print(f"Macro-averaged F1 Score: {macro_f1:.3f}")
        print(f"Subset Accuracy (Jaccard): {jaccard_samples:.3f}")
        print("\nClassification Report:")
        print(classification_report(y_true_bin, y_pred_bin, target_names=self.mlb.classes_, zero_division=0))
        print("="*58 + "\n")
        # --- 평가 로직 종료 ---

        self.model = model
        self.dl_device = device
        self.is_trained = True
        self.last_retrain_date = datetime.utcnow()
        self.save_model()

    def should_retrain(self) -> bool:
        if not self.is_trained:
            return True
        if not self.last_retrain_date:
            return True
        days_since_last_train = (datetime.utcnow() - self.last_retrain_date).days
        return days_since_last_train >= 7

    def predict_categories(self, age: int, gender: str, mbti: str, purpose: str, fashionstyle: str, prefercolor: str) -> tuple:
        # ... (내용 동일)
        if not self.is_trained:
            raise ValueError("모델이 훈련되지 않았습니다. 먼저 train()을 호출하세요.")
        input_dict = {
            'age': age,
            'gender': gender,
            'mbti': mbti,
            'purpose': purpose,
            'fashionstyle': fashionstyle,
            'prefercolor': prefercolor
        }
        print(f"[DEBUG] raw input_dict: {input_dict}")
        input_dict = self.preprocess_input(input_dict)
        print(f"[DEBUG] preprocessed input_dict: {input_dict}")
        input_data = pd.DataFrame([input_dict])

        # # 예측 시에도 MBTI 특성 공학 동일하게 적용 (임시 비활성화)
        # if 'mbti' in input_data.columns:
        #     mbti_val = input_data['mbti'].iloc[0].upper()
        #     if len(mbti_val) == 4 and mbti_val[0] in 'EI' and mbti_val[1] in 'SN' and mbti_val[2] in 'TF' and mbti_val[3] in 'JP':
        #         input_data['mbti_ie'] = mbti_val[0]
        #         input_data['mbti_sn'] = mbti_val[1]
        #         input_data['mbti_tf'] = mbti_val[2]
        #         input_data['mbti_jp'] = mbti_val[3]
        #     else: # 유효하지 않은 경우 Unknown 처리
        #         input_data['mbti_ie'] = 'U'
        #         input_data['mbti_sn'] = 'U'
        #         input_data['mbti_tf'] = 'U'
        #         input_data['mbti_jp'] = 'U'
        #     input_data = input_data.drop('mbti', axis=1)


        # 훈련 시와 동일하게 원-핫 인코딩 적용
        for col, dummy_cols in self.onehot_columns.items():
            if col in input_data.columns:
                input_data[col] = input_data[col].astype(str).fillna('')
                dummies = input_data[col].str.get_dummies(sep=',').add_prefix(f"{col}_")
                # 훈련 데이터에 있던 모든 더미 컬럼을 기준으로 재정렬 (없는 컬럼은 0으로 채움)
                dummies = dummies.reindex(columns=dummy_cols, fill_value=0)
                input_data = pd.concat([input_data.drop(col, axis=1), dummies], axis=1)

        # 훈련 시와 동일하게 레이블 인코딩 적용
        for column in self.label_encoders:
            if column in self.label_encoders:
                le = self.label_encoders[column]
                values = input_data[column].values
                # isin은 Series에만 사용 가능하므로 Series로 변환
                s = pd.Series(values)
                unknown_mask = ~s.isin(le.classes_)
                if unknown_mask.any():
                    # 가장 흔한 값 또는 기본값으로 대체
                    replacement_label = le.classes_[0] if len(le.classes_) > 0 else ''
                    input_data.loc[unknown_mask, column] = replacement_label
                    print(f"Warning: Unknown label '{values[unknown_mask][0]}' in column '{column}' replaced with '{replacement_label}'")
                input_data[column] = le.transform(input_data[column])

        # 훈련 시점의 최종 컬럼 순서와 동일하게 맞춤
        input_data = input_data.reindex(columns=self.training_columns, fill_value=0)

        # --- 예측 시에도 선택적 스케일링 적용 ---
        # 1. 연속형/범주형 컬럼 분리
        input_continuous_df = input_data[self.continuous_cols]
        input_categorical_df = input_data.drop(columns=self.continuous_cols)

        # 2. 저장된 scaler로 연속형 데이터만 변환
        input_continuous_scaled = self.scaler.transform(input_continuous_df)

        # 3. 스케일링된 데이터와 범주형 데이터를 결합
        input_scaled = np.hstack((input_continuous_scaled, input_categorical_df.values))
        # --- 스케일링 종료 ---


        self.model.eval()
        device = self.dl_device if hasattr(self, 'dl_device') else torch.device('cpu')
        input_tensor = torch.tensor(input_scaled, dtype=torch.float32).to(device)
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.sigmoid(logits).cpu().numpy()[0]
        y_pred_bin = (probs > 0.5).astype(int).reshape(1, -1)
        predicted_categories = self.mlb.inverse_transform(y_pred_bin)[0]
        confidences = {self.mlb.classes_[i]: float(probs[i]) for i in range(len(self.mlb.classes_))}
        return predicted_categories, confidences

    def get_recommendation_reason(self, predicted_categories: List[str], age: int, gender: str) -> str:
        reasons = []
        if age < 25:
            reasons.append("젊은 층에게 인기 있는")
        elif age < 40:
            reasons.append("성인층에게 선호되는")
        else:
            reasons.append("성숙한 분위기의")
        if gender == "남":
            reasons.append("남성에게 적합한")
        elif gender == "여":
            reasons.append("여성에게 어울리는")
        else:
            reasons.append("모든 성별에게 매력적인")
        category_reasons = {
            "citrus": "상큼하고 경쾌한",
            "floral": "우아하고 로맨틱한",
            "woody": "깊고 안정감 있는",
            "oriental": "신비롭고 매혹적인",
            "musk": "포근하고 따뜻한",
            "aquatic": "시원하고 깨끗한",
            "green": "자연스럽고 상쾌한",
            "gourmand": "달콤하고 매력적인",
            "powdery": "부드럽고 우아한",
            "fruity": "달콤하고 생기있는",
            "aromatic": "허브향이 풍부한",
            "chypre": "고급스럽고 세련된",
            "fougere": "클래식하고 남성적인",
            "amber": "따뜻하고 달콤한",
            "spicy": "강렬하고 매혹적인"
        }
        for category in predicted_categories:
            if category in category_reasons:
                reasons.append(category_reasons[category])
                break
        if not reasons:
            reasons.append("개성 있는")
        return " ".join(reasons) + " 향수입니다."

    def save_model(self):
        try:
            os.makedirs(os.path.dirname(self.dl_model_filepath), exist_ok=True)
            torch.save(self.model.state_dict(), self.dl_model_filepath)
            params = {
                'label_encoders': self.label_encoders,
                'scaler': self.scaler,
                'mlb': self.mlb,
                'is_trained': self.is_trained,
                'last_retrain_date': self.last_retrain_date,
                'onehot_columns': self.onehot_columns,
                'training_columns': self.training_columns,
                'continuous_cols': self.continuous_cols,
                'input_dim': self.model.net[0].in_features # 학습된 모델의 실제 입력 차원 저장
            }
            joblib.dump(params, self.dl_model_params_filepath)
            print(f"[DEBUG] 딥러닝 모델 저장: {self.dl_model_filepath}")
        except Exception as e:
            print(f"딥러닝 모델 저장 실패: {e}")

    def load_model(self):
        try:
            if os.path.exists(self.dl_model_filepath) and os.path.exists(self.dl_model_params_filepath):
                params = joblib.load(self.dl_model_params_filepath)
                self.label_encoders = params['label_encoders']
                self.scaler = params['scaler']
                self.mlb = params['mlb']
                self.is_trained = params['is_trained']
                self.last_retrain_date = params['last_retrain_date']
                self.onehot_columns = params['onehot_columns']
                self.training_columns = params.get('training_columns', []) # 하위 호환성을 위해 get 사용
                self.continuous_cols = params.get('continuous_cols', ['age']) # 하위 호환성
                input_dim = params['input_dim'] # 저장된 실제 입력 차원 사용
                output_dim = len(self.mlb.classes_)
                self.model = self.MLP(input_dim, output_dim)
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                self.model.load_state_dict(torch.load(self.dl_model_filepath, map_location=device))
                self.model.to(device)
                self.dl_device = device
                print("딥러닝 모델 로드 완료!")
            else:
                print("저장된 딥러닝 모델 파일이 없습니다. 새로 훈련합니다.")
                self.train()
        except Exception as e:
            print(f"딥러닝 모델 로드 실패: {e}")
            print("새로 훈련합니다.")
            self.train()

    def simplify_perfume_category_list(self, category_text):
        """
        복합 향수 카테고리를 리스트로 변환하고, 각 항목을 19개 표준 카테고리(영문)로 강력하게 매핑합니다.
        괄호, 설명, 띄어쓰기, 오타, 유사 표현 등도 모두 표준 카테고리로 매핑. 매핑 실패시 'other'.
        플로럴 계열(white floral, light floral, floral)은 모두 'floral'로 통일.
        """
        import re
        if pd.isna(category_text):
            return []
        
        # --- 명확성과 유지보수성을 위해 재구성된 매핑 규칙 ---
        # 하나의 개념은 하나의 카테고리로만 매핑되도록 모순을 해결하고, 키워드를 통합합니다.
        mapping = {
            # Floral 계열 (통합)
            '화이트 플로럴': 'floral', '라이트 플로럴': 'floral', '플로럴': 'floral', 'white floral': 'floral', 'light floral': 'floral',
            '장미': 'floral', 'rose': 'floral', '자스민': 'floral', '백합': 'floral', '꽃': 'floral',

            # Woody 계열 (통합)
            '우디': 'woody', '우드': 'woody', '나무': 'woody', '샌달우드': 'woody', '시더우드': 'woody', '숲': 'woody',

            # Citrus 계열
            '시트러스': 'citrus', '상큼': 'citrus', '레몬': 'citrus', '자몽': 'citrus', '베르가못': 'citrus',

            # 기타 주요 카테고리 (한글/영문/유사어 포함)
            '머스크': 'musk', '포근': 'musk',
            '아쿠아틱': 'aquatic', '바다': 'aquatic', '비누': 'aquatic',
            '그린': 'green', '풀': 'green', '허브': 'green',
            '아로마틱': 'aromatic', '라벤더': 'aromatic',
            '프루티': 'fruity', '과일': 'fruity',
            '스파이시': 'spicy', '후추': 'spicy',
            '구르망': 'gourmand', '달콤': 'gourmand', '바닐라': 'gourmand',
            '파우더리': 'powdery', '파우더': 'powdery',
            '오리엔탈': 'oriental', '신비': 'oriental',
            '시프레': 'chypre',
            '푸제르': 'fougere',
            '앰버': 'amber',
            '캐쥬얼': 'casual', '일상': 'casual',
            '코지': 'cozy', '커피': 'cozy',
        }

        # 긴 키워드가 먼저 매칭되도록 정렬 (e.g., '화이트 플로럴'이 '플로럴'보다 먼저)
        sorted_keys = sorted(mapping.keys(), key=len, reverse=True)

        def clean_label(label):
            label = str(label)
            label = re.sub(r'\([^)]*\)', '', label)
            label = re.sub(r'[^\w가-힣 ]', '', label)
            label = label.strip().lower()
            return label
        raw_cats = re.split(r'[,/]|\n|\t', str(category_text))
        result = set()
        for raw in raw_cats:
            cleaned = clean_label(raw)
            if not cleaned:
                continue
            
            # 정렬된 키로 매칭하여 가장 구체적인 키워드를 먼저 찾음
            for key in sorted_keys:
                if key in cleaned:
                    result.add(mapping[key])
                    break

        return list(result) 

    NOTE_CATEGORY_MAP = {
        "top": ["citrus", "fruity", "aquatic", "green"],
        "middle": ["floral", "powdery", "spicy", "aromatic", "fougere"],
        "base": ["amber", "oriental", "chypre", "gourmand", "cozy", "musk", "woody"]
    }

    def recommend_notes_by_confidence(self, confidence_dict):
        """
        confidence_dict: {카테고리명: 확률, ...}
        각 노트별로 NOTE_CATEGORY_MAP에 해당하는 카테고리 중 confidence가 가장 높은 향조를 추천
        """
        result = {}
        for note, categories in self.NOTE_CATEGORY_MAP.items():
            best_cat = None
            best_conf = -1
            for cat in categories:
                conf = confidence_dict.get(cat, 0)
                if conf > best_conf:
                    best_cat = cat
                    best_conf = conf
            result[note] = {"category": best_cat, "confidence": best_conf}
        return result 