# Can Blood run a Levanter training step through XLA?

- Task issue — [#230](https://github.com/marin-community/marin-logbooks/issues/230)
- Status — CPU study complete. A blax port matched Levanter on normalization and projection tests. It built the small graph faster, but JAX ran the compiled updates faster. Keep JAX for training pending accelerator tests.
- Research branch — [codex/230-levanter-blood](https://github.com/marin-community/marin-logbooks/tree/codex/230-levanter-blood)
- Notebook at commit — [Notebook](https://github.com/marin-community/marin-logbooks/blob/5415c210207e487b4caf9283f79d3451dbd73fc1/logbooks/230-levanter-blood/notebook.md)
- Marin contributions — None. [Experimental blax fork](https://github.com/hammer/blax/tree/c352f24632b12601f9c2cda9c24fef19f743d087)
