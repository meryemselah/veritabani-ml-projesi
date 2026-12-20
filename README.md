# Telco Churn Prediction Pipeline

PostgreSQL 16, Python (`pandas`, `scikit-learn`, `psycopg2`) ve Docker Compose ile uçtan uca müşteri kaybı (churn) tahmin boru hattı.

## Çalıştırma
```bash
docker compose up --build --abort-on-container-exit
```

## Doğrulama
```bash
docker compose up -d db
docker exec -i pg-ml-compose psql -U postgres -d ml_projesi -c "SELECT COUNT(*) FROM raw_customers; SELECT COUNT(*) FROM ml_predictions;"
```
