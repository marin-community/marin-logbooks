# Can H100s skip empty attention tiles while isolating packed control prefixes?

- Task issue — [#249](https://github.com/marin-community/marin-logbooks/issues/249)
- Status — Active. Forward and reverse tile lists matched the dense mask in 48 synthetic cases. Investigating a float32 discrepancy on H100.
- Research branch — [research/249-prefix-attention](https://github.com/marin-community/marin-logbooks/tree/research/249-prefix-attention)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/83c7c32f229157ed1bdd25feb4195a66212be94d/logbooks/249-prefix-attention/notebook.md)
- Marin contributions — None yet
