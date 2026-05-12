import jax


def covariance(samples, kind='full', subtract_mean=True):
    if subtract_mean:
        mean_zero_samples = samples - samples.mean(axis=0)[None, :]
    else:
        mean_zero_samples = samples

    if kind == 'full':
        # GEMM-based: dispatches to BLAS GEMM (much faster than the (N,d,d)
        # broadcast for moderate N, d). Equivalent: (X-mean).T @ (X-mean) / N.
        N = mean_zero_samples.shape[0]
        C = (mean_zero_samples.T @ mean_zero_samples) / N
    elif kind == 'diag':
        C = jax.numpy.diag((mean_zero_samples ** 2).mean(axis=0))
    else:
        raise ValueError(f'Unknown covariance kind: {kind}')

    return C
