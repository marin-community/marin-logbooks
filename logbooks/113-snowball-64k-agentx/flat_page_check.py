"""Exercise rank-local BF16 addresses above the signed 32-bit element limit."""
import jax
import jax.numpy as jnp
import numpy as np

from levanter.grug.attention._fa4_cute_paged import gpu_paged_prefill
from levanter.grug.attention._paged_gpu import gpu_paged_attention


def check(count, window):
    # Only the final physical page is populated. Every visible V is exactly one.
    pages = jnp.zeros((count, 128, 10, 128), dtype=jnp.bfloat16)
    pages = pages.at[-1].set(1)
    table = jnp.asarray([[count - 1, -1]], dtype=jnp.int32)
    q = jnp.ones((128, 5, 4, 128), dtype=jnp.bfloat16)
    result = gpu_paged_prefill(q, pages, jnp.array([128]), table, jnp.array([0, 128]), jnp.array(1),
                               sm_scale=128**-0.5, sliding_window=window, soft_cap=None)
    np.testing.assert_array_equal(result, 1)
    result = gpu_paged_attention(q[:1], pages, table, jnp.array([[0, 128]]), 128**-0.5, max_splits=16)
    np.testing.assert_array_equal(result, 1)
    print("LAST_PAGE_OK", count, flush=True)


if __name__ == "__main__":
    check(7 * 3072, None)
    check(19 * 1024, 4096)
