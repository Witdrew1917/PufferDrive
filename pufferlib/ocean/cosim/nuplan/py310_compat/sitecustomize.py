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
