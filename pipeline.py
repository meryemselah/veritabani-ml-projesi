import pandas as pd
import psycopg2
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import os

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "ml_projesi"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", "postgres"),
}


def load_csv_to_db(conn):
    df = pd.read_csv("data/dataset.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["tenure", "MonthlyCharges", "TotalCharges", "Churn"]).copy()
    df["churn_bin"] = df["Churn"].map({"Yes": 1, "No": 0})
    df = df.dropna(subset=["churn_bin"])

    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE ml_predictions, raw_customers RESTART IDENTITY;")
        rows = [
            (
                str(r["customerID"]),
                int(r["tenure"]),
                float(r["MonthlyCharges"]),
                float(r["TotalCharges"]),
                str(r["Contract"]),
                str(r["InternetService"]),
                int(r["churn_bin"]),
            )
            for _, r in df.iterrows()
        ]
        cur.executemany(
            """
            INSERT INTO raw_customers
                (customer_id, tenure, monthly_charges, total_charges, contract, internet_service, churn)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            rows,
        )
    conn.commit()
    print(f"DB'ye aktarilan satir: {len(rows)}")


def train_and_write_back(conn):
    df = pd.read_sql(
        """
        SELECT id, tenure, monthly_charges, total_charges, contract, internet_service, churn
        FROM raw_customers
        ORDER BY id
        """,
        conn,
    )

    features = ["tenure", "monthly_charges", "total_charges", "contract", "internet_service"]
    X = df[features]
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["tenure", "monthly_charges", "total_charges"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["contract", "internet_service"]),
        ]
    )

    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )

    model.fit(X_train, y_train)
    preds_test = model.predict(X_test)

    print(f"Accuracy : {accuracy_score(y_test, preds_test):.4f}")
    print(f"Precision: {precision_score(y_test, preds_test):.4f}")
    print(f"Recall   : {recall_score(y_test, preds_test):.4f}")
    print(f"F1-score : {f1_score(y_test, preds_test):.4f}")

    all_preds = model.predict(X)
    all_probs = model.predict_proba(X)[:, 1]

    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE ml_predictions RESTART IDENTITY;")
        pred_rows = [
            (int(rec_id), int(pred), float(prob), "RandomForestClassifier")
            for rec_id, pred, prob in zip(df["id"], all_preds, all_probs)
        ]
        cur.executemany(
            """
            INSERT INTO ml_predictions (customer_record_id, prediction, probability, model_name)
            VALUES (%s, %s, %s, %s)
            """,
            pred_rows,
        )
    conn.commit()
    print(f"DB'ye geri yazilan tahmin: {len(pred_rows)}")


def main():
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        load_csv_to_db(conn)
        train_and_write_back(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()