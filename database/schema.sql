-- ============================================================================
-- AI-Powered Fake News Detection and Verification System - MySQL schema
--
-- Normally you do NOT run this file by hand: `python database/init_db.py`
-- creates the database named in .env (DB_NAME) and then executes this file.
--
-- Manual alternative (MySQL command line client):
--   CREATE DATABASE fake_news_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
--   USE fake_news_db;
--   SOURCE database/schema.sql;
--
-- There are intentionally NO INSERT statements: no default or demo accounts exist.
-- Every account is created by a person through the Registration page.
-- ============================================================================

CREATE TABLE IF NOT EXISTS users (
    id                    INT UNSIGNED NOT NULL AUTO_INCREMENT,
    full_name             VARCHAR(100)  NOT NULL,
    email                 VARCHAR(254)  NOT NULL,
    username              VARCHAR(30)   NOT NULL,
    password_hash         VARCHAR(255)  NOT NULL,          -- salted hash, never the password itself
    failed_login_attempts TINYINT UNSIGNED NOT NULL DEFAULT 0,
    locked_until          DATETIME      NULL,
    last_login_at         DATETIME      NULL,
    created_at            TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at            TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    UNIQUE KEY uq_users_email (email),
    UNIQUE KEY uq_users_username (username)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS user_settings (
    user_id                INT UNSIGNED  NOT NULL,
    preferred_model        VARCHAR(30)   NOT NULL DEFAULT 'auto',
    verification_threshold DECIMAL(3,2)  NOT NULL DEFAULT 0.80,   -- below this confidence => "needs verification"
    updated_at             TIMESTAMP     NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    PRIMARY KEY (user_id),
    CONSTRAINT fk_settings_user FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS analysis_history (
    id               BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    user_id          INT UNSIGNED    NOT NULL,                      -- owner of the record
    headline         VARCHAR(500)    NOT NULL DEFAULT '',
    article_text     MEDIUMTEXT      NOT NULL,
    prediction       ENUM('REAL','FAKE','NEEDS_VERIFICATION') NOT NULL,  -- final verdict shown to the user
    model_prediction ENUM('REAL','FAKE') NOT NULL,                  -- what the model leaned towards
    confidence       DECIMAL(5,2)    NOT NULL,                      -- percent, 50.00 - 100.00
    prob_real        DECIMAL(5,2)    NOT NULL,
    prob_fake        DECIMAL(5,2)    NOT NULL,
    model_used       VARCHAR(40)     NOT NULL,
    word_count       INT UNSIGNED    NOT NULL DEFAULT 0,
    explanation      JSON            NULL,
    created_at       TIMESTAMP       NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (id),
    KEY idx_history_user_created (user_id, created_at),
    KEY idx_history_user_prediction (user_id, prediction),
    CONSTRAINT fk_history_user FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
