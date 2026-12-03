import argparse, inspect, typing

class ArgParser:

    def __init__(self, *a, **k):
        self._fn = None

    def command(self, singleton=False, **k):

        def deco(fn):
            self._fn = fn
            return fn
        return deco

    def __call__(self, argv=None):
        fn = self._fn
        sig = inspect.signature(fn)
        (pname, param), = sig.parameters.items()
        Model = param.annotation
        ap = argparse.ArgumentParser()
        for name, f in Model.model_fields.items():
            ann = f.annotation
            origin = typing.get_origin(ann)
            kw = {}
            if origin in (list, typing.List):
                kw.update(nargs='+', type=typing.get_args(ann)[0] if typing.get_args(ann) else str)
            elif ann in (int, float, str):
                kw['type'] = ann
            elif ann is bool:
                kw['type'] = lambda s: s.lower() in ('1', 'true', 'yes')
            if f.is_required():
                kw['required'] = True
            else:
                kw['default'] = f.get_default(call_default_factory=True)
            ap.add_argument('--' + name.replace('_', '-'), dest=name, **kw)
        a = ap.parse_args(argv)
        return fn(**{pname: Model(**vars(a))})
