"""Sphinx configuration of the Schlandals documentation.

Every code cell of the guide is executed when the documentation is built, so a guide that does
not match the library fails the build. The guide runs the examples of ``python/examples``, and
its learning chapter needs PyTorch.
"""

import os

import schlandals

# The guide imports the examples of the repository to run them: the kernels that execute the
# pages inherit this environment
EXAMPLES = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python", "examples"))
os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [EXAMPLES, os.environ.get("PYTHONPATH")]))

project = "Schlandals"
author = "Alexandre Dubray"
release = schlandals.__version__

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
]

html_theme = "furo"
html_title = f"Schlandals {release}"
html_static_path = ["_static"]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "amsmath"]

# Execute every code cell at each build; a failing cell fails the build.
nb_execution_mode = "force"
nb_execution_raise_on_error = True
nb_execution_timeout = 300
nb_merge_streams = True

autodoc_member_order = "bysource"
autodoc_typehints = "description"
