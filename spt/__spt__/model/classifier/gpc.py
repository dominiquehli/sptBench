from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import ConstantKernel, Kernel, Matern, RBF

from .. import sklearn_model


def __kernel_params(kernel):
    return dict(kernel=type(kernel).__name__, **{
        key: __kernel_params(value) if isinstance(value, Kernel) else value
        for key, value in kernel.get_params(deep=False).items()
    })


def __metadata(model, params):
    params['kernel'] = __kernel_params(params['kernel'])
    fitted = model.kernel_
    kernels = [fitted] if len(model.classes_) == 2 else fitted.kernels
    return {'fitted_kernels': [__kernel_params(k) for k in kernels]}


CLASSIFICATION_MODELS = {
    f'GPC:{name}': sklearn_model(GaussianProcessClassifier, kernel=ConstantKernel() * kernel,
                                n_restarts_optimizer=0, n_jobs=1, metadata=__metadata)
    for name, kernel in [('RBF', RBF()), ('Matern32', Matern(nu=1.5))]
}
