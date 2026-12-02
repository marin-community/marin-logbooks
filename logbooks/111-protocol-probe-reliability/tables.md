
T=0.7, top_p 1.0. Cells: rate at k=1 / pass^4 / pass^16.

| Model | Check | Followed | Right | Reasoning leaked |
| --- | --- | --- | --- | --- |
| Snowball SFT 10.05 | required_file | 1.00 / 0.98 / 0.94 | 0.99 / 0.95 / 0.81 |  |
| Snowball SFT 10.05 | tool_execution | 0.94 / 0.80 / 0.44 | 0.94 / 0.78 / 0.38 |  |
| Snowball SFT 10.05 | url_loading | 0.89 / 0.64 / 0.25 | 0.87 / 0.60 / 0.25 |  |
| Snowball SFT 10.05 | all | 0.94 / 0.81 / 0.54 | 0.93 / 0.78 / 0.48 | 2/768 |
| Snowball v0.1 | required_file | 0.77 / 0.38 / 0.00 | 0.77 / 0.37 / 0.00 |  |
| Snowball v0.1 | tool_execution | 0.96 / 0.86 / 0.50 | 0.85 / 0.54 / 0.06 |  |
| Snowball v0.1 | url_loading | 1.00 / 0.98 / 0.94 | 0.76 / 0.40 / 0.06 |  |
| Snowball v0.1 | all | 0.91 / 0.74 / 0.48 | 0.79 / 0.44 / 0.04 | 213/768 |
| Mochi | required_file | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |  |
| Mochi | tool_execution | 0.97 / 0.88 / 0.62 | 0.91 / 0.70 / 0.31 |  |
| Mochi | url_loading | 0.92 / 0.71 / 0.25 | 0.85 / 0.54 / 0.12 |  |
| Mochi | all | 0.96 / 0.86 / 0.62 | 0.92 / 0.75 / 0.48 | 69/768 |

Failure outcomes per check (counts out of 256):

| Model | Check | Outcomes other than pass |
| --- | --- | --- |
| Snowball SFT 10.05 | required_file | wrong answer 2, no file 1 |
| Snowball SFT 10.05 | tool_execution | fabricated 9, refused 3, malformed call 2, prose-wrapped 2 |
| Snowball SFT 10.05 | url_loading | refused 27, prose-wrapped 5, fabricated 1 |
| Snowball v0.1 | required_file | malformed call 47, no file 10, wrong answer 1, refused 1 |
| Snowball v0.1 | tool_execution | prose-wrapped 27, malformed call 8, </think> leak 2, error 1, wrong answer 1 |
| Snowball v0.1 | url_loading | prose-wrapped 54, </think> leak 6, malformed call 1 |
| Mochi | required_file |  |
| Mochi | tool_execution | prose-wrapped 12, fabricated 5, out of turns 2, malformed call 2, refused 1 |
| Mochi | url_loading | prose-wrapped 18, refused 12, fabricated 9 |

T=1.0, top_p 1.0. Cells: rate at k=1 / pass^4 / pass^16.

| Model | Check | Followed | Right | Reasoning leaked |
| --- | --- | --- | --- | --- |
| Snowball v0.1 | required_file | 0.67 / 0.20 / 0.00 | 0.66 / 0.20 / 0.00 |  |
| Snowball v0.1 | tool_execution | 0.95 / 0.82 / 0.56 | 0.73 / 0.32 / 0.00 |  |
| Snowball v0.1 | url_loading | 0.98 / 0.94 / 0.75 | 0.59 / 0.11 / 0.00 |  |
| Snowball v0.1 | all | 0.87 / 0.65 / 0.44 | 0.66 / 0.21 / 0.00 | 217/768 |
| Mochi | required_file | 0.98 / 0.93 / 0.81 | 0.97 / 0.90 / 0.69 |  |
| Mochi | tool_execution | 0.79 / 0.42 / 0.12 | 0.63 / 0.21 / 0.00 |  |
| Mochi | url_loading | 0.73 / 0.31 / 0.00 | 0.59 / 0.15 / 0.00 |  |
| Mochi | all | 0.84 / 0.55 / 0.31 | 0.73 / 0.42 / 0.23 | 109/768 |

Failure outcomes per check (counts out of 256):

| Model | Check | Outcomes other than pass |
| --- | --- | --- |
| Snowball v0.1 | required_file | malformed call 57, no file 27, wrong answer 3 |
| Snowball v0.1 | tool_execution | prose-wrapped 41, malformed call 12, </think> leak 8, wrong answer 4, out of turns 2, fabricated 1 |
| Snowball v0.1 | url_loading | prose-wrapped 80, </think> leak 20, error 3, refused 1 |
| Mochi | required_file | no file 4, wrong answer 2, malformed call 1 |
| Mochi | tool_execution | prose-wrapped 32, refused 27, fabricated 22, wrong answer 4, malformed call 4, out of turns 3, </think> leak 3 |
| Mochi | url_loading | refused 48, prose-wrapped 29, fabricated 13, wrong answer 8, malformed call 7 |
