"""Canonical COLMAP -> OpenMVS mesh reconstruction package.

The reconstruction plugs into the frozen contract layer:

- :mod:`reconstruct.mesh.contracts` — artifact/route data contracts,
- :mod:`reconstruct.mesh.config` — YAML loading + canonical config hash,
- :mod:`reconstruct.mesh.pipeline` — the stage dispatch table,
- :mod:`reconstruct.mesh.routes` — the canonical COLMAP -> OpenMVS route.
"""

__all__ = ["contracts", "config", "pipeline", "routes"]
