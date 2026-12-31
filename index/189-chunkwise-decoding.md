# Can a blockwise writer improve batch-one autoregressive decoding?

- Task issue — [#189](https://github.com/marin-community/marin-logbooks/issues/189)
- Status — Complete. The best hybrid trailed dense by 0.267 nats/token at matched speed, above the 0.10 threshold. Stop scaling this design.
- Research branch — [codex/189-chunkwise-decoding](https://github.com/marin-community/marin-logbooks/tree/codex/189-chunkwise-decoding)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/ad0acdb8caf5429b0a12f5e4fe4512ceb6fddac9/logbooks/189-chunkwise-decoding/notebook.md)
- Marin contributions — None. The tested hybrids missed the quality target.
