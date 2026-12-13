CREATE TABLE classification_logs (
    id SERIAL PRIMARY KEY,
    
    thrown_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    
    category VARCHAR(20) NOT NULL CHECK ( 
        category IN ('GLASS', 'PAPER', 'PLASTIC', 'MIXED')
    ),
    confidence REAL CHECK (confidence BETWEEN 0.0 AND 1.0),                       
    inference_time_s REAL NOT NULL,                        
    
    image_data BYTEA,                                     
    status VARCHAR(20) NOT NULL DEFAULT 'SUCCESS' CHECK (
        status IN ('SUCCESS', 'FALLBACK', 'ERROR')
    ),
    corrected_category VARCHAR(20) DEFAULT NULL CHECK (     
        corrected_category IN ('GLASS', 'PAPER', 'PLASTIC', 'MIXED')
    ),
    notes TEXT                                              
);

CREATE INDEX idx_classification_logs_thrown_at ON classification_logs(thrown_at DESC);

CREATE TABLE bin_compartments (
    category VARCHAR(20) PRIMARY KEY CHECK (
        category IN ('GLASS', 'PAPER', 'PLASTIC', 'MIXED')
    ),
    fill_level_percent INT NOT NULL DEFAULT 0 CHECK (fill_level_percent BETWEEN 0 AND 100),
    items_count INT NOT NULL DEFAULT 0,                     
    is_full_alert BOOLEAN NOT NULL DEFAULT FALSE,           
    last_updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    last_emptied_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

INSERT INTO bin_compartments (category, fill_level_percent, items_count, is_full_alert) VALUES
    ('GLASS', 0, 0, FALSE),
    ('PAPER', 0, 0, FALSE),
    ('PLASTIC', 0, 0, FALSE),
    ('MIXED', 0, 0, FALSE);