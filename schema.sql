CREATE TABLE IF NOT EXISTS raw_customers (
    id SERIAL PRIMARY KEY,
    customer_id VARCHAR(50),
    tenure INTEGER,
    monthly_charges DOUBLE PRECISION,
    total_charges DOUBLE PRECISION,
    contract VARCHAR(50),
    internet_service VARCHAR(50),
    churn INTEGER
);

CREATE TABLE IF NOT EXISTS ml_predictions (
    id SERIAL PRIMARY KEY,
    customer_record_id INTEGER REFERENCES raw_customers(id),
    prediction INTEGER,
    probability DOUBLE PRECISION,
    model_name VARCHAR(50),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_ml_predictions_record_id ON ml_predictions(customer_record_id);
