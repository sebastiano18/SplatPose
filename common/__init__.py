"""Shared code that implements docs/DATA_CONTRACT.md.

Every workstream reads and writes shared artifacts only through these modules:

- ``common.paths``  locations on the shared Drive (root from ``SPLATPOSE_ROOT``)
- ``common.io``     images, masks, maps, test index, metadata, synthetic splits
- ``common.poses``  pose conventions and conversions (owner: A)
- ``common.eval``   post-processing and metrics used for every method (owner: B)

Changing a constant or a format here changes the contract: open an issue with
the ``contract`` label first.
"""
