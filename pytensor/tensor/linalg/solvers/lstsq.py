import numpy as np

from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from pytensor.tensor.basic import as_tensor_variable
from pytensor.tensor.type import discrete_dtypes, iscalar, tensor, vector


def _solution_dtype(a, b):
    # NumPy linalg treats every integer or boolean operand as double precision.
    return np.result_type(
        *("float64" if v.dtype in discrete_dtypes else v.dtype for v in (a, b))
    )


class Lstsq(Op):
    __props__ = ()

    def make_node(self, x, y, rcond):
        x = as_tensor_variable(x)
        y = as_tensor_variable(y)
        rcond = as_tensor_variable(rcond)
        dtype = _solution_dtype(x, y)
        real_dtype = np.finfo(dtype).dtype
        n_cols = x.type.shape[1] if x.ndim == 2 else None
        return Apply(
            self,
            [x, y, rcond],
            [
                tensor(dtype=dtype, shape=(n_cols, *y.type.shape[1:])),
                vector(dtype=real_dtype),
                iscalar(),
                vector(dtype=real_dtype),
            ],
        )

    def perform(self, node, inputs, outputs):
        zz = np.linalg.lstsq(inputs[0], inputs[1], inputs[2])
        outputs[0][0] = zz[0]
        outputs[1][0] = zz[1]
        outputs[2][0] = np.asarray(zz[2])
        outputs[3][0] = zz[3]


lstsq = Lstsq()


class TensorSolve(Op):
    """
    PyTensor utilization of numpy.linalg.tensorsolve
    Class wrapper for tensorsolve function.

    """

    __props__ = ("axes",)

    def __init__(self, axes=None):
        self.axes = axes

    def make_node(self, a, b):
        a = as_tensor_variable(a)
        b = as_tensor_variable(b)
        axes = list(range(a.ndim))
        for axis in self.axes or ():
            axes.remove(axis)
            axes.append(axis)
        # NumPy reshapes the solution to the trailing axes after reordering.
        solution_axes = axes[b.ndim - a.ndim :]
        x = tensor(
            dtype=_solution_dtype(a, b),
            shape=tuple(a.type.shape[i] for i in solution_axes),
        )
        return Apply(self, [a, b], [x])

    def perform(self, node, inputs, outputs):
        (
            a,
            b,
        ) = inputs
        (x,) = outputs
        x[0] = np.linalg.tensorsolve(a, b, self.axes)


def tensorsolve(a, b, axes=None):
    """
    PyTensor utilization of numpy.linalg.tensorsolve.

    Solve the tensor equation ``a x = b`` for x.
    It is assumed that all indices of `x` are summed over in the product,
    together with the rightmost indices of `a`, as is done in, for example,
    ``tensordot(a, x, axes=len(b.shape))``.

    Parameters
    ----------
    a : array_like
        Coefficient tensor, of shape ``b.shape + Q``. `Q`, a tuple, equals
        the shape of that sub-tensor of `a` consisting of the appropriate
        number of its rightmost indices, and must be such that
        ``prod(Q) == prod(b.shape)`` (in which sense `a` is said to be
        'square').
    b : array_like
        Right-hand tensor, which can be of any shape.
    axes : tuple of ints, optional
        Axes in `a` to reorder to the right, before inversion.
        If None (default), no reordering is done.
    Returns
    -------
    x : ndarray, shape Q
    Raises
    ------
    LinAlgError
        If `a` is singular or not 'square' (in the above sense).
    """

    return TensorSolve(axes)(a, b)
