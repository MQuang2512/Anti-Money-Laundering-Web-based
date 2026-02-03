from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
import numpy as np
import oracledb
import joblib
import uuid
from datetime import datetime
import io
import os
from contextlib import contextmanager

from data_preprocessing import AMLDataPreprocessor

app = FastAPI(title="AML Risk Scoring System")

# Configuration
DB_CONFIG = {
    "user": "SYSTEM",
    "password": "admin123",
    "dsn": oracledb.makedsn(
        host="localhost",
        port=1521,
        sid="xe"
    )
}

MODEL_PATH = "models/xgboost_aml_model.pkl"
PREPROCESSOR_PATH = "models/preprocessor_state.pkl"

# Load model
try:
    model = joblib.load(MODEL_PATH)
    print("✓ Model loaded successfully")
except Exception as e:
    model = None
    print(f"⚠ Warning: Model not loaded - {e}")

# Load preprocessor (with fitted scalers)
try:
    preprocessor_state = joblib.load(PREPROCESSOR_PATH)
    
    # Restore preprocessor from saved state
    preprocessor = AMLDataPreprocessor()
    preprocessor.robust_scaler = preprocessor_state['robust_scaler']
    preprocessor.main_currencies = preprocessor_state['main_currencies']
    preprocessor.main_payment_formats = preprocessor_state['main_payment_formats']
    preprocessor.feature_columns = preprocessor_state['feature_columns']
    
    print("✓ Preprocessor loaded successfully")
    print(f"  - Main currencies: {preprocessor.main_currencies}")
    print(f"  - Main payment formats: {preprocessor.main_payment_formats}")
    print(f"  - Feature columns: {len(preprocessor.feature_columns)}")
except Exception as e:
    print(f"⚠ Warning: Preprocessor not found, creating new one - {e}")
    preprocessor = AMLDataPreprocessor()

# Batch size for processing
BATCH_SIZE = 5000


@contextmanager
def get_db_connection():
    conn = oracledb.connect(**DB_CONFIG)
    try:
        yield conn
    finally:
        conn.close()


def init_database():
    with get_db_connection() as conn:
        cursor = conn.cursor()
        
        # 1. Transactions table - CHỈ LÀ RAW DATA (KHÔNG CÓ LABEL)
        try:
            cursor.execute("""
                CREATE TABLE transactions (
                    transaction_id VARCHAR2(100) PRIMARY KEY,
                    transaction_time TIMESTAMP,
                    from_bank VARCHAR2(100),
                    account VARCHAR2(100),
                    to_bank VARCHAR2(100),
                    account_1 VARCHAR2(100),
                    amount_received NUMBER,
                    receiving_currency VARCHAR2(50),
                    amount_paid NUMBER,
                    payment_currency VARCHAR2(50),
                    payment_format VARCHAR2(50),
                    upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            print("Table 'transactions' created.")
        except oracledb.DatabaseError as e:
            error, = e.args
            if error.code == 955:
                print("Table 'transactions' already exists.")
            else:
                raise

        # 2. Upload jobs tracking
        try:
            cursor.execute("""
                CREATE TABLE upload_jobs (
                    job_id VARCHAR2(100) PRIMARY KEY,
                    filename VARCHAR2(500),
                    total_records NUMBER,
                    processed_records NUMBER DEFAULT 0,
                    status VARCHAR2(500),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    completed_at TIMESTAMP
                )
            """)
            print("Table 'upload_jobs' created.")
        except oracledb.DatabaseError as e:
            error, = e.args
            if error.code == 955:
                print("Table 'upload_jobs' already exists.")
            else:
                raise

        # 3. Risk scores - CHẠY SAU KHI CÓ DATA
        try:
            cursor.execute("""
                CREATE TABLE risk_scores (
                    id VARCHAR2(100) PRIMARY KEY,
                    transaction_id VARCHAR2(100),
                    account_id VARCHAR2(100),
                    risk_score NUMBER,
                    risk_level VARCHAR2(20),
                    prediction NUMBER(1),
                    processed_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (transaction_id) REFERENCES transactions(transaction_id)
                )
            """)
            print("Table 'risk_scores' created.")
        except oracledb.DatabaseError as e:
            error, = e.args
            if error.code == 955:
                print("Table 'risk_scores' already exists.")
            else:
                raise
        
        conn.commit()


def get_risk_level(score: float) -> str:
    if score >= 0.9:
        return "CRITICAL"
    elif score >= 0.8:
        return "HIGH"
    elif score >= 0.6:
        return "MEDIUM"
    else:
        return "LOW"


def upload_raw_data(job_id: str, df: pd.DataFrame):
    """CHỈ UPLOAD RAW DATA - KHÔNG PREDICT"""
    try:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute(
                "UPDATE upload_jobs SET status = :status WHERE job_id = :job_id",
                {"status": "UPLOADING", "job_id": job_id}
            )
            conn.commit()
            
            total_records = len(df)
            processed = 0
            
            # Process in batches
            for start_idx in range(0, total_records, BATCH_SIZE):
                end_idx = min(start_idx + BATCH_SIZE, total_records)
                batch_df = df.iloc[start_idx:end_idx].copy()
                
                # Generate transaction IDs
                transaction_ids = [str(uuid.uuid4()) for _ in range(len(batch_df))]
                
                # Prepare batch data - KHÔNG CẦN 'Is Laundering'
                trans_data = []
                for idx, (_, row) in enumerate(batch_df.iterrows()):
                    trans_data.append((
                        transaction_ids[idx],
                        row.get('Timestamp', row.get('timestamp')),
                        row.get('From Bank', row.get('from_bank')),
                        row.get('Account', row.get('account')),
                        row.get('To Bank', row.get('to_bank')),
                        row.get('Account.1', row.get('account_1')),
                        float(row.get('Amount Received', row.get('amount_received', 0))),
                        row.get('Receiving Currency', row.get('receiving_currency')),
                        float(row.get('Amount Paid', row.get('amount_paid', 0))),
                        row.get('Payment Currency', row.get('payment_currency')),
                        row.get('Payment Format', row.get('payment_format'))
                    ))
                
                # Batch insert
                cursor.executemany("""
                    INSERT INTO transactions (
                        transaction_id, transaction_time, from_bank, account, to_bank, 
                        account_1, amount_received, receiving_currency, 
                        amount_paid, payment_currency, payment_format
                    ) VALUES (
                        :1, TO_TIMESTAMP(:2, 'YYYY/MM/DD HH24:MI'), :3, :4, :5, :6, :7, :8, :9, :10, :11
                    )
                """, trans_data)
                
                conn.commit()
                
                # Update progress
                processed = end_idx
                cursor.execute(
                    "UPDATE upload_jobs SET processed_records = :processed WHERE job_id = :job_id",
                    {"processed": processed, "job_id": job_id}
                )
                conn.commit()
            
            # Mark upload completed
            cursor.execute("""
                UPDATE upload_jobs 
                SET status = :status, completed_at = CURRENT_TIMESTAMP, processed_records = :total
                WHERE job_id = :job_id
            """, {"status": "COMPLETED", "total": total_records, "job_id": job_id})
            conn.commit()
            
    except Exception as e:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE upload_jobs SET status = :status WHERE job_id = :job_id",
                {"status": f"FAILED: {str(e)}", "job_id": job_id}
            )
            conn.commit()
        raise


def run_risk_scoring(limit: Optional[int] = None):
    """CHẠY PREDICT CHO CÁC GIAO DỊCH CHƯA CÓ RISK SCORE"""
    import time
    start_time = time.time()
    
    try:
        print(f"\n{'='*80}")
        print(f"[PREDICT] Starting risk scoring at {datetime.now()}")
        print(f"[PREDICT] Limit: {limit if limit else 'ALL'}")
        print(f"{'='*80}\n")
        
        with get_db_connection() as conn:
            cursor = conn.cursor()
            
            # Lấy các transactions chưa được score
            if limit:
                cursor.execute("""
                    SELECT t.transaction_id, t.transaction_time, t.from_bank, t.account,
                           t.to_bank, t.account_1, t.amount_received, t.receiving_currency,
                           t.amount_paid, t.payment_currency, t.payment_format
                    FROM transactions t
                    LEFT JOIN risk_scores r ON t.transaction_id = r.transaction_id
                    WHERE r.transaction_id IS NULL
                    FETCH FIRST :limit ROWS ONLY
                """, {"limit": limit})
            else:
                cursor.execute("""
                    SELECT t.transaction_id, t.transaction_time, t.from_bank, t.account,
                           t.to_bank, t.account_1, t.amount_received, t.receiving_currency,
                           t.amount_paid, t.payment_currency, t.payment_format
                    FROM transactions t
                    LEFT JOIN risk_scores r ON t.transaction_id = r.transaction_id
                    WHERE r.transaction_id IS NULL
                """)
            
            rows = cursor.fetchall()
            
            print(f"[PREDICT] Fetched {len(rows)} unscored transactions from database")
            
            if not rows:
                return {"message": "No unscored transactions found", "scored": 0}
            
            # Sử dụng tên cột có dấu cách và chữ hoa như trong training data
            df = pd.DataFrame(rows, columns=[
                'transaction_id',      # Cột này sẽ drop sau
                'Timestamp',           # Giữ nguyên format gốc
                'From Bank',           # Giữ nguyên format gốc
                'Account',             # Giữ nguyên format gốc
                'To Bank',             # Giữ nguyên format gốc
                'Account.1',           # Giữ nguyên format gốc (có dấu chấm)
                'Amount Received',     # Giữ nguyên format gốc
                'Receiving Currency',  # Giữ nguyên format gốc
                'Amount Paid',         # Giữ nguyên format gốc
                'Payment Currency',    # Giữ nguyên format gốc
                'Payment Format'       # Giữ nguyên format gốc
            ])
            
            # Convert timestamp to string format matching training data
            df['Timestamp'] = pd.to_datetime(df['Timestamp']).dt.strftime('%Y/%m/%d %H:%M')
            
            # Lưu transaction_ids và accounts TRƯỚC KHI drop
            transaction_ids = df['transaction_id'].tolist()
            accounts = df['Account'].tolist()  # Chữ hoa vì chưa clean
            
            # Drop transaction_id column
            df_for_prediction = df.drop('transaction_id', axis=1)
            
            # ===== Preprocess - hàm clean_column_names sẽ tự convert =====
            # Bây giờ df_for_prediction có tên cột đúng format, 
            # clean_column_names() sẽ convert về lowercase + underscore
            print(f"[DEBUG] DataFrame columns before preprocess: {df_for_prediction.columns.tolist()}")
            print(f"[DEBUG] DataFrame shape: {df_for_prediction.shape}")
            print(f"[DEBUG] First row sample: {df_for_prediction.iloc[0].to_dict()}")
            
            X, _ = preprocessor.preprocess(
                df_for_prediction, 
                is_training=False, 
                has_target=False
            )
            
            print(f"[DEBUG] Features shape after preprocess: {X.shape}")
            
            # Predict
            if model:
                print(f"[DEBUG] Starting prediction for {len(transaction_ids)} transactions...")
                
                try:
                    predictions = model.predict(X)
                    print(f"[DEBUG] Predictions completed: {len(predictions)} results")
                    
                    risk_scores = model.predict_proba(X)[:, 1]
                    print(f"[DEBUG] Risk scores calculated: {len(risk_scores)} scores")
                    
                    # Batch insert risk scores
                    risk_data = []
                    for trans_id, account_id, pred, score in zip(transaction_ids, accounts, predictions, risk_scores):
                        risk_level = get_risk_level(score)
                        risk_data.append((
                            str(uuid.uuid4()),
                            trans_id,
                            account_id,
                            float(score),
                            risk_level,
                            int(pred)
                        ))
                    
                    print(f"[DEBUG] Prepared {len(risk_data)} records for insertion")
                    
                    cursor.executemany("""
                        INSERT INTO risk_scores (
                            id, transaction_id, account_id, risk_score, 
                            risk_level, prediction
                        ) VALUES (:1, :2, :3, :4, :5, :6)
                    """, risk_data)
                    
                    print(f"[DEBUG] Executing batch insert...")
                    conn.commit()
                    print(f"[DEBUG] ✓ Successfully inserted {len(risk_data)} risk scores")
                    
                    elapsed = time.time() - start_time
                    print(f"\n{'='*80}")
                    print(f"[PREDICT] Risk scoring COMPLETED")
                    print(f"[PREDICT] Processed: {len(transaction_ids)} transactions")
                    print(f"[PREDICT] Time elapsed: {elapsed:.2f} seconds")
                    print(f"[PREDICT] Speed: {len(transaction_ids)/elapsed:.2f} transactions/sec")
                    print(f"{'='*80}\n")
                    
                    return {
                        "message": "Risk scoring completed",
                        "scored": len(transaction_ids)
                    }
                    
                except Exception as pred_error:
                    print(f"[ERROR] Prediction/Insert failed: {pred_error}")
                    import traceback
                    traceback.print_exc()
                    raise
            else:
                print(f"[ERROR] Model not loaded!")
                return {
                    "message": "Model not loaded",
                    "scored": 0
                }
                
    except Exception as e:
        error_msg = f"Risk scoring failed: {str(e)}"
        print(f"[ERROR] {error_msg}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=error_msg)


# Models
class JobStatus(BaseModel):
    job_id: str
    filename: str
    total_records: int
    processed_records: int
    status: str
    created_at: str


@app.on_event("startup")
async def startup_event():
    init_database()


@app.post("/api/upload")
async def upload_transactions(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """Upload CSV file - CHỈ LƯU RAW DATA"""
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Create job
        job_id = str(uuid.uuid4())
        
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO upload_jobs (job_id, filename, total_records, status)
                VALUES (:1, :2, :3, :4)
            """, (job_id, file.filename, len(df), "PENDING"))
            conn.commit()
        
        # Upload raw data in background
        background_tasks.add_task(upload_raw_data, job_id, df)
        
        return {
            "job_id": job_id,
            "message": "Upload started",
            "total_records": len(df)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/predict/run")
async def trigger_risk_scoring(
    background_tasks: BackgroundTasks,
    limit: Optional[int] = None
):
    """CHẠY RISK SCORING CHO CÁC GIAO DỊCH CHƯA ĐƯỢC SCORE"""
    background_tasks.add_task(run_risk_scoring, limit)
    return {
        "message": "Risk scoring started",
        "note": "Processing transactions without risk scores"
    }


@app.get("/api/predict/status")
async def get_prediction_status():
    """Kiểm tra số lượng transactions chưa được score"""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT COUNT(*) 
            FROM transactions t
            LEFT JOIN risk_scores r ON t.transaction_id = r.transaction_id
            WHERE r.transaction_id IS NULL
        """)
        unscored = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM transactions")
        total = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM risk_scores")
        scored = cursor.fetchone()[0]
        
        return {
            "total_transactions": total,
            "scored_transactions": scored,
            "unscored_transactions": unscored,
            "completion_percentage": round((scored / total * 100) if total > 0 else 0, 2)
        }


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Get upload job status"""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT job_id, filename, total_records, processed_records, 
                   status, TO_CHAR(created_at, 'YYYY-MM-DD HH24:MI:SS')
            FROM upload_jobs 
            WHERE job_id = :job_id
        """, {"job_id": job_id})
        
        row = cursor.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Job not found")
        
        return {
            "job_id": row[0],
            "filename": row[1],
            "total_records": row[2],
            "processed_records": row[3],
            "status": row[4],
            "created_at": row[5]
        }


@app.get("/api/dashboard/stats")
async def get_dashboard_stats():
    """Get dashboard statistics"""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM transactions")
        total_transactions = cursor.fetchone()[0]
        
        cursor.execute("""
            SELECT COUNT(DISTINCT account_id) 
            FROM risk_scores 
            WHERE risk_level IN ('HIGH', 'CRITICAL')
        """)
        suspicious_accounts = cursor.fetchone()[0]
        
        cursor.execute("""
            SELECT COUNT(*) 
            FROM risk_scores 
            WHERE risk_level IN ('HIGH', 'CRITICAL')
        """)
        high_risk_alerts = cursor.fetchone()[0]
        
        return {
            "total_transactions": total_transactions,
            "suspicious_accounts": suspicious_accounts,
            "high_risk_alerts": high_risk_alerts,
            "model_accuracy": 92.5
        }


@app.get("/api/dashboard/risk-distribution")
async def get_risk_distribution():
    """Get risk distribution"""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT risk_level, COUNT(*) 
            FROM risk_scores 
            GROUP BY risk_level
        """)
        
        distribution = {"critical": 0, "high": 0, "medium": 0, "low": 0}
        for row in cursor.fetchall():
            level = row[0].lower()
            distribution[level] = row[1]
        
        total = sum(distribution.values())
        if total > 0:
            return {
                "critical": round(distribution["critical"] / total * 100),
                "high": round(distribution["high"] / total * 100),
                "medium": round(distribution["medium"] / total * 100),
                "low": round(distribution["low"] / total * 100)
            }
        
        return distribution


@app.get("/api/dashboard/suspicious-transactions")
async def get_suspicious_transactions(limit: int = 10):
    """Get suspicious transactions"""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT r.account_id, t.amount_paid, t.payment_currency, 
                   r.risk_score, r.risk_level
            FROM risk_scores r
            JOIN transactions t ON r.transaction_id = t.transaction_id
            WHERE r.risk_level IN ('HIGH', 'CRITICAL')
            ORDER BY r.risk_score DESC
            FETCH FIRST :limit ROWS ONLY
        """, {"limit": limit})
        
        transactions = []
        for row in cursor.fetchall():
            transactions.append({
                "account_id": row[0],
                "amount": float(row[1]),
                "currency": row[2],
                "risk_score": float(row[3]),
                "flag": row[4]
            })
        
        return transactions


@app.get("/api/account/{account_id}/details")
async def get_account_details(account_id: str):
    """Get account risk details"""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT risk_score, risk_level
            FROM risk_scores
            WHERE account_id = :account_id
            ORDER BY processed_date DESC
            FETCH FIRST 1 ROWS ONLY
        """, {"account_id": account_id})
        
        risk_data = cursor.fetchone()
        if not risk_data:
            raise HTTPException(status_code=404, detail="Account not found")
        
        cursor.execute("""
            SELECT t.transaction_time, t.to_bank, t.account_1, t.amount_paid, 
                   t.payment_currency, r.risk_score
            FROM transactions t
            JOIN risk_scores r ON t.transaction_id = r.transaction_id
            WHERE r.account_id = :account_id
            ORDER BY t.transaction_time DESC
            FETCH FIRST 5 ROWS ONLY
        """, {"account_id": account_id})
        
        transactions = []
        for row in cursor.fetchall():
            transactions.append({
                "timestamp": row[0].strftime("%Y-%m-%d %H:%M"),
                "to_account": row[2],
                "amount": float(row[3]),
                "currency": row[4],
                "risk_score": float(row[5])
            })
        
        return {
            "account_id": account_id,
            "risk_score": float(risk_data[0]),
            "risk_level": risk_data[1],
            "recent_transactions": transactions
        }


@app.get("/api/network/connections")
async def get_transaction_network(account_id: Optional[str] = None):
    """Get transaction network data"""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        
        if account_id:
            cursor.execute("""
                SELECT DISTINCT t.account, t.account_1, r.risk_score
                FROM transactions t
                JOIN risk_scores r ON t.transaction_id = r.transaction_id
                WHERE t.account = :account_id OR t.account_1 = :account_id
                FETCH FIRST 50 ROWS ONLY
            """, {"account_id": account_id})
        else:
            cursor.execute("""
                SELECT DISTINCT t.account, t.account_1, r.risk_score
                FROM transactions t
                JOIN risk_scores r ON t.transaction_id = r.transaction_id
                WHERE r.risk_level IN ('HIGH', 'CRITICAL')
                FETCH FIRST 50 ROWS ONLY
            """)
        
        nodes = set()
        edges = []
        
        for row in cursor.fetchall():
            from_acc = row[0]
            to_acc = row[1]
            risk = float(row[2])
            
            nodes.add(from_acc)
            nodes.add(to_acc)
            edges.append({
                "from": from_acc,
                "to": to_acc,
                "risk_score": risk
            })
        
        return {
            "nodes": [{"id": node} for node in nodes],
            "edges": edges
        }


@app.delete("/api/data/clear")
async def clear_all_data():
    """Clear all data from database"""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM risk_scores")
        cursor.execute("DELETE FROM transactions")
        cursor.execute("DELETE FROM upload_jobs")
        conn.commit()
    
    return {"message": "All data cleared successfully"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)