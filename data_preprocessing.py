import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from imblearn.under_sampling import RandomUnderSampler
import warnings
warnings.filterwarnings('ignore')


class AMLDataPreprocessor:
    """
    Class để xử lý dữ liệu Anti-Money Laundering
    """
    
    def __init__(self):
        self.robust_scaler = RobustScaler()
        self.main_currencies = ['US Dollar', 'Euro', 'Yuan', 'UK Pound']
        self.main_payment_formats = ['ACH', 'Cheque', 'Credit Card', 'Cash']
        self.feature_columns = None
        
    def undersample_data(self, file_path, chunk_size=100000):
        """
        Thực hiện undersampling dữ liệu để cân bằng classes
        """
        rus = RandomUnderSampler(random_state=42)
        undersampled_data = pd.DataFrame()
        
        for chunk in pd.read_csv(file_path, chunksize=chunk_size):
            X_chunk = chunk.drop('Is Laundering', axis=1)
            y_chunk = chunk['Is Laundering']
            
            if len(y_chunk.unique()) > 1:
                X_rus, y_rus = rus.fit_resample(X_chunk, y_chunk)
                chunk_rus = pd.concat([X_rus, y_rus], axis=1)
                undersampled_data = pd.concat([undersampled_data, chunk_rus], ignore_index=True)
        
        return undersampled_data
    
    def clean_column_names(self, df):
        """
        Chuẩn hóa tên cột: lowercase, thay thế khoảng trắng và dấu chấm
        """
        df.columns = [col.replace(' ', '_').replace('.', '_').lower() for col in df.columns]
        return df
    
    def extract_datetime_features(self, df, timestamp_col='timestamp'):
        """
        Trích xuất các features từ timestamp
        """
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        
        df['month'] = df[timestamp_col].dt.month
        df['day'] = df[timestamp_col].dt.day
        df['day_of_week'] = df[timestamp_col].dt.dayofweek
        df['hour'] = df[timestamp_col].dt.hour
        df['minute'] = df[timestamp_col].dt.minute
        
        # Loại bỏ các bản ghi có năm 2023 và tháng 12
        df = df[df[timestamp_col].dt.year != 2023]
        df = df[df[timestamp_col].dt.month != 12]
        
        # Xóa cột timestamp gốc
        df = df.drop(columns=[timestamp_col])
        
        return df
    
    def encode_currencies(self, df, is_training=True):
        """
        Encode currencies thành one-hot với nhóm 'Others'
        """
        others_category = 'Others'
        
        if 'receiving_currency' in df.columns:
            df['receiving_currency'] = df['receiving_currency'].apply(
                lambda x: x if x in self.main_currencies else others_category
            )
        
        if 'payment_currency' in df.columns:
            df['payment_currency'] = df['payment_currency'].apply(
                lambda x: x if x in self.main_currencies else others_category
            )
        
        # Get dummies cho các cột tồn tại
        currency_cols = [col for col in ['receiving_currency', 'payment_currency'] if col in df.columns]
        if currency_cols:
            df = pd.get_dummies(df, columns=currency_cols)
        
        return df
    
    def encode_payment_format(self, df, is_training=True):
        """
        Encode payment format thành one-hot với nhóm 'Others'
        """
        others_payment_format = 'Others'
        
        if 'payment_format' in df.columns:
            df['payment_format'] = df['payment_format'].apply(
                lambda x: x if x in self.main_payment_formats else others_payment_format
            )
            df = pd.get_dummies(df, columns=['payment_format'])
        
        return df
    
    def encode_categorical_columns(self, df, columns_to_encode=['from_bank', 'to_bank', 'account', 'account_1']):
        """
        Encode các cột categorical bằng frequency encoding
        """
        for col in columns_to_encode:
            if col in df.columns:
                encoding = df[col].value_counts(normalize=True)
                df[col] = df[col].map(encoding)
        
        return df
    
    def scale_numerical_features(self, df, is_training=True, columns_to_scale=['amount_received', 'amount_paid']):
        """
        Scale các features số bằng RobustScaler
        """
        cols_to_scale = [col for col in columns_to_scale if col in df.columns]
        
        if cols_to_scale:
            if is_training:
                df[cols_to_scale] = self.robust_scaler.fit_transform(df[cols_to_scale])
            else:
                df[cols_to_scale] = self.robust_scaler.transform(df[cols_to_scale])
        
        return df
    
    def preprocess(self, df, is_training=True, has_target=True):
        """
        Pipeline xử lý đầy đủ cho dữ liệu
        
        Args:
            df: DataFrame cần xử lý
            is_training: True nếu là training data
            has_target: True nếu có cột target
            
        Returns:
            X: Features đã xử lý
            y: Target (nếu has_target=True), None otherwise
        """
        # Make a copy
        df = df.copy()
        
        # Clean column names
        df = self.clean_column_names(df)
        
        # Tách target nếu có
        if has_target and 'is_laundering' in df.columns:
            y = df['is_laundering']
            X = df.drop('is_laundering', axis=1)
        else:
            y = None
            X = df.copy()
        
        # Extract datetime features
        if 'timestamp' in X.columns:
            X = self.extract_datetime_features(X)
        
        # Encode currencies
        X = self.encode_currencies(X, is_training)
        
        # Encode payment format
        X = self.encode_payment_format(X, is_training)
        
        # Encode categorical columns
        X = self.encode_categorical_columns(X)
        
        # Scale numerical features
        X = self.scale_numerical_features(X, is_training)
        
        # ===== CRITICAL: Align columns with training data =====
        if not is_training and self.feature_columns is not None:
            # Thêm các cột thiếu với giá trị 0
            for col in self.feature_columns:
                if col not in X.columns:
                    X[col] = 0
            
            # Chỉ giữ lại các cột trong feature_columns và đúng thứ tự
            X = X[self.feature_columns]
        
        # Lưu feature columns nếu là training
        if is_training:
            self.feature_columns = X.columns.tolist()
        
        return X, y
    
    def preprocess_for_database(self, input_file, output_file=None):
        """
        Xử lý dữ liệu từ file và lưu kết quả
        """
        df = pd.read_csv(input_file)
        X, y = self.preprocess(df, is_training=True, has_target=True)
        
        if y is not None:
            processed_df = X.copy()
            processed_df['is_laundering'] = y
        else:
            processed_df = X
        
        if output_file:
            processed_df.to_csv(output_file, index=False)
            print(f"Đã lưu dữ liệu đã xử lý vào {output_file}")
        
        return processed_df


if __name__ == "__main__":
    preprocessor = AMLDataPreprocessor()
    print("Data preprocessing module loaded successfully!")