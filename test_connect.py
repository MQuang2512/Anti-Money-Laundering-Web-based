# test_connection.py
import oracledb

try:
    conn = oracledb.connect(
        user="SYSTEM",
        password="admin123",
        dsn=oracledb.makedsn(
            host="localhost",
            port=1521,
            sid="xe"
        )
    )
    print("✓ Connected to Oracle Database successfully!")
    
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM v$version")
    version = cursor.fetchone()
    print(f"Oracle Version: {version[0]}")
    
    conn.close()
    
except Exception as e:
    print(f"✗ Connection failed: {e}")