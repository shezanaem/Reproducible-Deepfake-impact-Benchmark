"""
Registry for adapters (detectors).

This module provides a registration mechanism.
"""


class Registry:
    """
    A registry to map strings to classes.

    Example:
ADAPTER = Registry('adapter')
@ADAPTER.register_module(module_name='stil')
class STILAdapter(BaseAdapter):
    pass
    """

    def __init__(self, name):
        self._name = name
        self._module_dict = dict()

    def __len__(self):
        return len(self._module_dict)

    def __contains__(self, key):
        return key in self._module_dict

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self._name}, items={self._module_dict})"

    @property
    def name(self):
        return self._name

    @property
    def module_dict(self):
        return self._module_dict

    def get(self, key):
        """Get the registry record."""
        if key not in self._module_dict:
            raise KeyError(f"{key} is not in the {self._name} registry")
        return self._module_dict[key]

    def register_module(self, module_name=None, force=False, module=None):
        """Register a module as a decorator or direct call."""
        if module is not None:
            self._register_module(module_class=module, module_name=module_name, force=force)
            return module

        def _register(cls):
            self._register_module(module_class=cls, module_name=module_name, force=force)
            return cls

        return _register

    def _register_module(self, module_class, module_name=None, force=False):
        """Register a module class under `module_name`."""
        if module_name is None:
            module_name = module_class.__name__

        if not force and module_name in self._module_dict:
            raise KeyError(f"{module_name} is already registered in {self._name}")

        self._module_dict[module_name] = module_class


# Create the global ADAPTER registry
ADAPTER = Registry("adapter")
