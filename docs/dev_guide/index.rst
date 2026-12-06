===============
Developer guide
===============

Installing the latest development version
-----------------------------------------

.. |Python| image:: https://img.shields.io/pypi/pyversions/btrack

``btrack`` has been tested with |Python| on ``macos``, ``ubuntu`` and ``windows``.
The tracker and hypothesis engine are written in Rust (``crates/btrack_core``) with a Python wrapper via PyO3.

If you would rather install the latest development version, and/or compile directly from source, you will need a `Rust toolchain <https://rustup.rs>`__ (``cargo`` and ``rustc``). Installing with ``pip`` compiles the Rust core extension (``_btrack_core``) automatically via ``setuptools-rust``:

.. code:: sh

    git clone https://github.com/quantumjot/btrack.git
    cd btrack
    pip install -e .

To run the Rust core unit tests directly:

.. code:: sh

    cargo test -p btrack_core

If developing the documentation then run the following

.. code:: sh

    pip install -e .[docs]

Releasing
---------

Releases are published to PyPI automatically when a tag is pushed to GitHub.

.. code-block:: sh

    # Set next version number
    export RELEASE=x.x.x

    # Create tags
    git commit --allow-empty -m "Release $RELEASE"
    git tag -a v$RELEASE -m "v$RELEASE"

    # Push
    git push upstream --tags
