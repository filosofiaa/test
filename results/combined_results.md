| block      | method                  | bits_per_parameter | STE | steps | K-means | val_loss           |
|------------|-------------------------|--------------------|-----|-------|---------|--------------------|
| Referencia | FP32                    | 32                 | No  | 0     | No      | 1.4936531841754914 |
| Escalar    | INT8                    | 8                  | No  | 0     | No      | 1.493896484375     |
| Escalar    | INT4 NF4                | 4                  | No  | 0     | No      | 1.498291015625     |
| Escalar    | INT4 FP4                | 4                  | No  | 0     | No      | 1.5039794921875    |
| Escalar    | FLOAT4                  | 4                  | No  | 0     | No      | —                  |
| Escalar    | FLOAT8                  | 8                  | No  | 0     | No      | —                  |
| Vectorial  | K-means PTQ             | 2                  | No  | 0     | Sí      | 1.6493457555770874 |
| Vectorial  | K-means QAT             | 2                  | Sí  | 600   | Sí      | 1.4893612951040267 |
| Vectorial  | E-means PTQ             | 2                  | No  | 0     | No      | 1.6320576608180999 |
| Vectorial  | E-means QAT             | 2                  | Sí  | 600   | No      | 1.491351929306984  |
| Vectorial  | Soft-Lloyd PTQ (8 bits) | 8                  | No  | 0     | No      | 1.493836224079132  |
| Vectorial  | Soft-Lloyd QAT (8 bits) | 8                  | No  | 600   | No      | 1.5024874538183213 |
| Vectorial  | Soft-Lloyd PTQ (7 bits) | 7                  | No  | 0     | No      | 1.4936403155326843 |
| Vectorial  | Soft-Lloyd QAT (7 bits) | 7                  | No  | 600   | No      | 1.5014028251171112 |
| Vectorial  | Soft-Lloyd PTQ (6 bits) | 6                  | No  | 0     | No      | 1.4940520495176315 |
| Vectorial  | Soft-Lloyd QAT (6 bits) | 6                  | No  | 600   | No      | 1.5018684417009354 |
| Vectorial  | Soft-Lloyd PTQ (5 bits) | 5                  | No  | 0     | No      | 1.4940589874982835 |
| Vectorial  | Soft-Lloyd QAT (5 bits) | 5                  | No  | 600   | No      | 1.5022978782653809 |
| Vectorial  | Soft-Lloyd PTQ (4 bits) | 4                  | No  | 0     | No      | 1.4980982393026352 |
| Vectorial  | Soft-Lloyd QAT (4 bits) | 4                  | No  | 600   | No      | 1.5012135982513428 |
| Vectorial  | Soft-Lloyd PTQ (3 bits) | 3                  | No  | 0     | No      | 1.5159018605947494 |
| Vectorial  | Soft-Lloyd QAT (3 bits) | 3                  | No  | 600   | No      | 1.4995929509401322 |
| Vectorial  | Soft-Lloyd PTQ (2 bits) | 2                  | No  | 0     | No      | 1.6852003544569016 |
| Vectorial  | Soft-Lloyd QAT (2 bits) | 2                  | No  | 600   | No      | 1.5196073472499847 |
