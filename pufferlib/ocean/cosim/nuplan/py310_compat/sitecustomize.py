# Put on PYTHONPATH by scripts/eval_nuplan.py for the simulation process and its workers.
# interPlan (a85024a) does `from collections import Generator`, removed in Python 3.10; alias it to
# collections.abc so the external checkout stays unmodified.
import collections
import collections.abc

if not hasattr(collections, "Generator"):
    collections.Generator = collections.abc.Generator

# nuBoard's bokeh==2.4.3 (devkit pin) uses np.bool8, removed in numpy 2.
import numpy

if not hasattr(numpy, "bool8"):
    numpy.bool8 = numpy.bool_

# Python >= 3.14 argparse validates help with `'%' in help`; hydra-core 1.3 passes a non-str LazyCompletionHelp.
import argparse

if hasattr(argparse.ArgumentParser, "_check_help"):
    _check_help = argparse.ArgumentParser._check_help

    def _check_str_help(self, action):
        if isinstance(action.help, str):
            _check_help(self, action)

    argparse.ArgumentParser._check_help = _check_str_help
