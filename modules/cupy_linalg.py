import cupy as cp


def eigvals_by_growth_rate(matrix, batch_size=32768):
    """Return batched matrix eigenvalues sorted by descending imaginary part."""
    matrix = cp.asarray(matrix)
    flat_matrix = matrix.reshape(-1, matrix.shape[-2], matrix.shape[-1])
    eigenvalues = cp.empty(
        (flat_matrix.shape[0], flat_matrix.shape[-1]),
        dtype=matrix.dtype,
    )

    for start in range(0, flat_matrix.shape[0], batch_size):
        stop = min(start + batch_size, flat_matrix.shape[0])
        eigenvalues[start:stop] = cp.linalg.eigvals(flat_matrix[start:stop])

    eigenvalues = eigenvalues.reshape(matrix.shape[:-2] + (matrix.shape[-1],))
    order = cp.argsort(-eigenvalues.imag, axis=-1)
    sorted_eigenvalues = cp.take_along_axis(eigenvalues, order, axis=-1)
    return cp.asnumpy(sorted_eigenvalues)
