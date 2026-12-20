# API reference

## Modelling

```{eval-rst}
.. currentmodule:: schlandals

.. autoclass:: ProblemBuilder
   :members:

.. autoclass:: Problem
   :members:
```

## Reading files

```{eval-rst}
.. autofunction:: read
.. autofunction:: read_cnf
.. autofunction:: read_uai
.. autofunction:: read_graph
.. autofunction:: problem_of
```

## Search

```{eval-rst}
.. autofunction:: solve

.. autoclass:: SearchConfig
   :members:

.. autoclass:: Solution
   :members:

.. autoclass:: Branching
   :members:

.. autoclass:: Caching
   :members:
```

## Structure

```{eval-rst}
.. autofunction:: structure
```

## Compilation

```{eval-rst}
.. autofunction:: compile

.. autoclass:: CompilationConfig
   :members:

.. autoclass:: Compilation
   :members:

.. autoclass:: Circuit
   :members:
```

## Learning

```{eval-rst}
.. autoclass:: Queries
   :members:

.. automodule:: schlandals.torch
   :members:
```

## Settings and errors

```{eval-rst}
.. currentmodule:: schlandals

.. autofunction:: set_num_threads
.. autofunction:: num_threads
.. autofunction:: set_data_log

.. autoexception:: InvalidProblemError
.. autoexception:: InvalidArgumentError
.. autoexception:: IncompleteError
```
