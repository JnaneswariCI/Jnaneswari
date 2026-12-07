-- Q1. Successful recharge revenue by plan
SELECT p.plan_name, SUM(r.amount_inr) AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2) AS mean_inr,
       COUNT(DISTINCT s.subscriber_id) AS subscribers
FROM recharges AS r
JOIN subscribers AS s USING (subscriber_id)
JOIN plans AS p USING (plan_id)
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- Q2. Subscribers without a successful recharge
SELECT s.subscriber_id, s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3. Window rankings within each city
WITH totals AS (
    SELECT s.city, s.subscriber_id, COALESCE(SUM(r.amount_inr), 0) AS total
    FROM subscribers AS s
    LEFT JOIN recharges AS r
        ON r.subscriber_id = s.subscriber_id AND r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT city, subscriber_id, total,
       RANK() OVER (PARTITION BY city ORDER BY total DESC) AS rank,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total DESC) AS dense_rank,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total DESC, subscriber_id) AS row_num
FROM totals
ORDER BY city, row_num;

-- Q4. Running successful recharge total for TP00010
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success'
ORDER BY recharge_date, recharge_id;

