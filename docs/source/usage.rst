Usage
=====

Initialize configuration
------------------------

.. code-block:: bash

   uv run tensor-foundry init-config

Train a model
-------------

.. code-block:: bash

   uv run tensor-foundry train --config config.yaml --output runs

The training run writes:

- ``model.pt``: trained model state dict
- ``summary.json``: final metrics
