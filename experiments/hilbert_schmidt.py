"""Compute the extremal initial growth rates and the explicit four-qubit state pair (Supplementary Information)."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from adaptive_lrqte import dissipative_tfim, exact_dynamics
from adaptive_lrqte.exact import trace_distance


def growth_rates():
    # Pauli basis I,X,Y,Z, orthonormal in the Hilbert-Schmidt inner product.
    single = np.diag([0., -.5, -.5, -1.])
    single[3, 0] = -1.  # Relaxation to |1>.
    symmetric = sparse.csr_matrix((single + single.T) / 2)
    local_sum = sparse.csr_matrix((1, 1))
    rates = []
    for n in range(1, 6):
        local_sum = sparse.kronsum(symmetric, local_sum, format="csr")
        traceless = local_sum[1:, 1:]
        rates.append(float(eigsh(traceless, k=1, which="LA", return_eigenvectors=False,
                                 v0=np.random.default_rng(7).normal(size=4**n-1))[0]))
    return rates


def result():
    op = np.array([[0., 1.], [1., 0.]]) / np.sqrt(2.)
    diag = np.diag([np.sin(np.pi/8), np.cos(np.pi/8)])
    for _ in range(3):
        op = np.kron(op, diag)
    model = dissipative_tfim(4, J=1., h=.5, gamma=1.)
    times = [0., .1]
    a, b = (exact_dynamics(model, np.eye(16)/16 + sign*op/32, times) for sign in (1., -1.))
    return dict(max_growth_n1_to_n5=growth_rates(), Jt=times,
                explicit_pair_HS=[float(np.linalg.norm(x-y)) for x,y in zip(a,b)],
                explicit_pair_TD=[trace_distance(x,y) for x,y in zip(a,b)])
