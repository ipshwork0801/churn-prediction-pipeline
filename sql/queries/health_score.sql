-- Customer Health Scoring Model
-- Mirrors real-world CS health scoring logic
-- Weights based on predictive churn indicators

WITH base AS (
    SELECT
        customer_id,
        company_name,
        industry,
        contract_value,
        last_login_days_ago,
        support_tickets_last_90d,
        features_used,
        total_features,
        nps_score,
        payment_delays,
        churned,

        -- Feature adoption score (0-25 points)
        ROUND((features_used::DECIMAL / total_features) * 25, 2) AS adoption_score,

        -- Engagement score (0-25 points)
        CASE
            WHEN last_login_days_ago <= 7  THEN 25
            WHEN last_login_days_ago <= 14 THEN 20
            WHEN last_login_days_ago <= 30 THEN 15
            WHEN last_login_days_ago <= 60 THEN 5
            ELSE 0
        END AS engagement_score,

        -- Support health score (0-25 points)
        CASE
            WHEN support_tickets_last_90d = 0 THEN 25
            WHEN support_tickets_last_90d <= 2 THEN 20
            WHEN support_tickets_last_90d <= 5 THEN 10
            WHEN support_tickets_last_90d <= 10 THEN 5
            ELSE 0
        END AS support_score,

        -- NPS score (0-15 points)
        CASE
            WHEN nps_score >= 8 THEN 15
            WHEN nps_score >= 6 THEN 10
            WHEN nps_score >= 4 THEN 5
            ELSE 0
        END AS nps_health_score,

        -- Payment health (0-10 points)
        CASE
            WHEN payment_delays = 0 THEN 10
            WHEN payment_delays = 1 THEN 5
            ELSE 0
        END AS payment_score

    FROM customers
),

final AS (
    SELECT
        *,
        -- Total health score (0-100)
        (adoption_score + engagement_score + support_score + nps_health_score + payment_score) AS health_score,

        -- Health band
        CASE
            WHEN (adoption_score + engagement_score + support_score + nps_health_score + payment_score) >= 75 THEN 'GREEN'
            WHEN (adoption_score + engagement_score + support_score + nps_health_score + payment_score) >= 50 THEN 'YELLOW'
            ELSE 'RED'
        END AS health_band

    FROM base
)

SELECT
    customer_id,
    company_name,
    industry,
    contract_value,
    health_score,
    health_band,
    adoption_score,
    engagement_score,
    support_score,
    nps_health_score,
    payment_score,
    churned
FROM final
ORDER BY health_score ASC;
