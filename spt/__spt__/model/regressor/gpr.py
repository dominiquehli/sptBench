from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern, RBF, WhiteKernel

from .. import sklearn_model


def __kernel_params(kernel):
    return dict(kernel=type(kernel).__name__, **{
        key: __kernel_params(value) if isinstance(value, Kernel) else value
        for key, value in kernel.get_params(deep=False).items()
    })


def __metadata(model, params):
    params['kernel'] = __kernel_params(params['kernel'])
    kernels = [est.kernel_ for est in model.estimators_]
    return {'fitted_kernels': [__kernel_params(k) for k in kernels]}


REGRESSION_MODELS = {
    f'GPR:{name}': sklearn_model(GaussianProcessRegressor, kernel=ConstantKernel() * kernel + WhiteKernel(),
                                n_restarts_optimizer=0, normalize_y=False, metadata=__metadata)
    for name, kernel in [('RBF', RBF()), ('Matern32', Matern(nu=1.5))]
}
