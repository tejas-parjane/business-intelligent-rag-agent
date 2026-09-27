-- ===========================================================================
-- Deterministic seed data for the simulated business replica.
-- Idempotent: truncates then repopulates. Safe to re-run.
-- ===========================================================================

TRUNCATE {{BUSINESS_SCHEMA}}.order_items,
         {{BUSINESS_SCHEMA}}.orders,
         {{BUSINESS_SCHEMA}}.sales_targets,
         {{BUSINESS_SCHEMA}}.products,
         {{BUSINESS_SCHEMA}}.customers
    RESTART IDENTITY CASCADE;

INSERT INTO {{BUSINESS_SCHEMA}}.customers (customer_id, customer_name, segment, region, country, industry, arr_usd, onboarded_on, is_active) VALUES
    (1,  'Northwind Traders',    'Enterprise', 'EMEA', 'Germany',     'Manufacturing', 480000.00, '2019-03-14', true),
    (2,  'Contoso Retail',       'Mid-Market', 'AMER', 'United States','Retail',       142000.00, '2020-07-01', true),
    (3,  'Fabrikam Logistics',   'Enterprise', 'APAC', 'Singapore',   'Logistics',     610000.00, '2018-11-22', true),
    (4,  'Tailspin Air',         'SMB',        'AMER', 'United States','Aviation',       38000.00, '2022-01-09', true),
    (5,  'Wide World Importers', 'Enterprise', 'AMER', 'United States','Wholesale',    725000.00, '2017-05-30', false),
    (6,  'Adventure Works',      'Mid-Market', 'APAC', 'Japan',       'Technology',    198000.00, '2021-02-17', true),
    (7,  'Litware Inc',          'Mid-Market', 'EMEA', 'United Kingdom','Software',   165000.00, '2020-09-03', true),
    (8,  'Proseware GmbH',       'SMB',        'EMEA', 'Germany',     'Consulting',     52000.00, '2023-04-11', true),
    (9,  'Trey Research',        'Enterprise', 'AMER', 'United States','Healthcare',   395000.00, '2019-12-05', true),
    (10, 'VanArsdel Ltd',        'SMB',        'APAC', 'Australia',   'Energy',         67000.00, '2022-08-19', true),
    (11, 'Blue Yonder Analytics','Mid-Market', 'AMER', 'Canada',      'Technology',    121000.00, '2021-10-27', true),
    (12, 'Coho Vineyard',        'SMB',        'AMER', 'United States','Agriculture',    29000.00, '2023-01-30', false);

INSERT INTO {{BUSINESS_SCHEMA}}.products (product_id, product_name, category, unit_price, cost_usd) VALUES
    (1,  'Analytics Platform',   'Software',     1200.00,  310.00),
    (2,  'Data Pipeline Add-on', 'Software',      450.00,  120.00),
    (3,  'Premium Support',      'Services',      800.00,  400.00),
    (4,  'Onboarding Package',   'Services',     2500.00, 1500.00),
    (5,  'Managed Hosting',      'Services',      600.00,  480.00),
    (6,  'Embedded Dashboard',   'Software',      950.00,  260.00),
    (7,  'Custom Report Builder','Software',      380.00,   95.00),
    (8,  'Training Workshop',    'Services',     1800.00,  900.00);

INSERT INTO {{BUSINESS_SCHEMA}}.orders (order_id, customer_id, order_date, status, channel, region, total_usd, discount_pct) VALUES
    (1001,  1, '2025-01-15', 'completed', 'direct',  'EMEA',  48500.00,  5.00),
    (1002,  2, '2025-01-22', 'completed', 'partner', 'AMER',  18400.00,  0.00),
    (1003,  3, '2025-02-04', 'completed', 'direct',  'APAC',  96200.00, 12.00),
    (1004,  4, '2025-02-11', 'cancelled', 'online',  'AMER',   6200.00,  0.00),
    (1005,  5, '2025-02-19', 'completed', 'direct',  'AMER', 128400.00, 15.00),
    (1006,  6, '2025-03-03', 'completed', 'online',  'APAC',  27400.00,  0.00),
    (1007,  7, '2025-03-14', 'completed', 'partner', 'EMEA',  33100.00,  8.00),
    (1008,  1, '2025-04-02', 'completed', 'direct',  'EMEA',  61800.00, 10.00),
    (1009,  9, '2025-04-18', 'completed', 'direct',  'AMER',  74500.00,  0.00),
    (1010, 11, '2025-05-06', 'completed', 'online',  'AMER',  21300.00,  3.00),
    (1011,  3, '2025-05-21', 'completed', 'direct',  'APAC',  58900.00,  0.00),
    (1012, 10, '2025-06-09', 'pending',   'online',  'APAC',  14200.00,  0.00),
    (1013,  6, '2025-06-25', 'completed', 'partner', 'APAC',  36800.00,  7.50),
    (1014,  2, '2025-07-07', 'completed', 'direct',  'AMER',  29700.00,  0.00),
    (1015,  8, '2025-07-23', 'completed', 'online',  'EMEA',   9400.00,  0.00),
    (1016,  7, '2025-08-05', 'refunded',  'direct',  'EMEA',  25600.00,  0.00),
    (1017,  9, '2025-08-19', 'completed', 'direct',  'AMER',  88300.00, 11.00),
    (1018, 12, '2025-09-02', 'cancelled', 'online',  'AMER',   3100.00,  0.00),
    (1019,  1, '2025-09-16', 'completed', 'direct',  'EMEA',  55200.00,  0.00),
    (1020,  3, '2025-10-01', 'completed', 'partner', 'APAC', 104800.00, 14.00),
    (1021,  5, '2025-10-15', 'completed', 'direct',  'AMER',  47600.00,  0.00),
    (1022,  2, '2025-11-04', 'completed', 'online',  'AMER',  15800.00,  5.00),
    (1023,  6, '2025-11-21', 'completed', 'direct',  'APAC',  39200.00,  0.00),
    (1024, 11, '2025-12-08', 'completed', 'partner', 'AMER',  22600.00,  0.00);

INSERT INTO {{BUSINESS_SCHEMA}}.order_items (order_id, product_id, quantity, unit_price) VALUES
    (1001, 1, 30, 1200.00), (1001, 3, 10,  800.00),
    (1002, 1, 12, 1200.00), (1002, 7, 8,   380.00),
    (1003, 1, 60, 1200.00), (1003, 3, 25,  800.00), (1003, 4, 5, 2500.00),
    (1005, 1, 90, 1200.00), (1005, 4, 12, 2500.00),
    (1006, 6, 20,  950.00), (1006, 2, 10,  450.00),
    (1007, 1, 22, 1200.00), (1007, 5, 9,   600.00),
    (1008, 1, 40, 1200.00), (1008, 6, 12,  950.00),
    (1009, 1, 50, 1200.00), (1009, 3, 16,  800.00),
    (1011, 1, 38, 1200.00), (1011, 2, 14,  450.00),
    (1013, 8, 10, 1800.00), (1013, 7, 15,  380.00),
    (1014, 1, 18, 1200.00), (1014, 3, 6,   800.00),
    (1017, 1, 55, 1200.00), (1017, 4, 12, 2500.00),
    (1019, 1, 35, 1200.00), (1019, 7, 12,  380.00),
    (1020, 1, 70, 1200.00), (1020, 3, 30,  800.00), (1020, 4, 8, 2500.00),
    (1023, 6, 24,  950.00), (1023, 2, 12,  450.00);

INSERT INTO {{BUSINESS_SCHEMA}}.sales_targets (target_id, region, quarter, fiscal_year, target_usd) VALUES
    (1, 'AMER', 'Q1', 2025, 250000.00),
    (2, 'AMER', 'Q2', 2025, 260000.00),
    (3, 'AMER', 'Q3', 2025, 275000.00),
    (4, 'AMER', 'Q4', 2025, 300000.00),
    (5, 'EMEA', 'Q1', 2025, 180000.00),
    (6, 'EMEA', 'Q2', 2025, 190000.00),
    (7, 'EMEA', 'Q3', 2025, 195000.00),
    (8, 'EMEA', 'Q4', 2025, 210000.00),
    (9, 'APAC', 'Q1', 2025, 150000.00),
    (10,'APAC', 'Q2', 2025, 165000.00),
    (11,'APAC', 'Q3', 2025, 175000.00),
    (12,'APAC', 'Q4', 2025, 190000.00);
