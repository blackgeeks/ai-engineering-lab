# Refund timing
Approved refunds reach the customer within five to seven business days. Weekends and bank holidays do not count.

# Failed payments
A failed payment is retried three times with a growing delay. After the last attempt the order is marked unpaid and the customer gets an email.

# Reconciliation
The daily settlement report lists every captured transaction. Finance uses it to match bank records against the ledger and flags any difference.

# Idempotency keys
Send a unique idempotency key with each charge request. If the same key arrives twice, the second request returns the first result, so there is no duplicate charge.

# Card data
Full card numbers are never stored. Support staff see only the last four digits, and the payment provider holds the rest.
