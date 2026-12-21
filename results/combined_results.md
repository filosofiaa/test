| block      | method                      | bits_per_parameter | STE | steps | K-means | val_loss           |
|------------|-----------------------------|--------------------|-----|-------|---------|--------------------|
| Referencia | FP32                        | 32                 | No  | 0     | No      | 1.4936531841754914 |
| Escalar    | INT8                        | 8                  | No  | 0     | No      | 1.493896484375     |
| Escalar    | INT4 NF4                    | 4                  | No  | 0     | No      | 1.498291015625     |
| Escalar    | INT4 FP4                    | 4                  | No  | 0     | No      | 1.5039794921875    |
| Vectorial  | K-means PTQ                 | 2                  | No  | 0     | Sí      | 1.6494234949350357 |
| Vectorial  | K-means QAT                 | 2                  | Sí  | 600   | Sí      | 1.4899080246686935 |
| Vectorial  | E-means PTQ                 | 2                  | No  | 0     | No      | 1.6320576608180999 |
| Vectorial  | E-means QAT                 | 2                  | Sí  | 600   | No      | 1.491351929306984  |
| Vectorial  | VQ-Lloyd QAT                | 2                  | Sí  | 600   | Sí      | 1.4882765114307404 |
| Vectorial  | Soft-VQ-Lloyd QAT           | 2                  | No  | 600   | Sí      | 3.255471962690353  |
| Vectorial  | Soft-VQ-Lloyd annealing QAT | 2                  | No  | 600   | Sí      | 20.596997690200805 |
| Escalar    | Soft-Lloyd PTQ (8 bits)     | 8                  | No  | 0     | No      | 1.493836224079132  |
| Escalar    | Soft-Lloyd QAT (8 bits)     | 8                  | No  | 600   | No      | 1.5024874538183213 |
| Escalar    | Soft-Lloyd PTQ (7 bits)     | 7                  | No  | 0     | No      | 1.4936403155326843 |
| Escalar    | Soft-Lloyd QAT (7 bits)     | 7                  | No  | 600   | No      | 1.5014028251171112 |
| Escalar    | Soft-Lloyd PTQ (6 bits)     | 6                  | No  | 0     | No      | 1.4940520495176315 |
| Escalar    | Soft-Lloyd QAT (6 bits)     | 6                  | No  | 600   | No      | 1.5018684417009354 |
| Escalar    | Soft-Lloyd PTQ (5 bits)     | 5                  | No  | 0     | No      | 1.4940589874982835 |
| Escalar    | Soft-Lloyd QAT (5 bits)     | 5                  | No  | 600   | No      | 1.5022978782653809 |
| Escalar    | Soft-Lloyd PTQ (4 bits)     | 4                  | No  | 0     | No      | 1.4980982393026352 |
| Escalar    | Soft-Lloyd QAT (4 bits)     | 4                  | No  | 600   | No      | 1.5012135982513428 |
| Escalar    | Soft-Lloyd PTQ (3 bits)     | 3                  | No  | 0     | No      | 1.5159018605947494 |
| Escalar    | Soft-Lloyd QAT (3 bits)     | 3                  | No  | 600   | No      | 1.4995929509401322 |
| Escalar    | Soft-Lloyd PTQ (2 bits)     | 2                  | No  | 0     | No      | 1.6852003544569016 |
| Escalar    | Soft-Lloyd QAT (2 bits)     | 2                  | No  | 600   | No      | 1.5196073472499847 |
