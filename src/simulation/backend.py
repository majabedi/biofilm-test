import importlib

class Backend:
    def __init__(self, device):
        if device == 'gpu':
            try:
                self.xp = importlib.import_module('cupy')
            except ImportError:
                raise ImportError("CuPy not installed. Please install it to use GPU.")
        else:
            self.xp = importlib.import_module('numpy')

    def array(self, *args, **kwargs):
        return self.xp.array(*args, **kwargs)

    def random(self, size):
        return self.xp.random.rand(*size)

    def norm(self, arr):
        return self.xp.linalg.norm(arr)

def get_backend(device):
    return Backend(device)
