"""Reproduce the compact P-arm prompt variant without exposing labels to generation."""

COMPACT_RULE = (
    "For edits involving phosphorus substituents (R1, R2, or R1+R2), prefer compact "
    "substituents with common ligand precedents. Avoid unnecessarily long flexible "
    "chains and excessive branching. Preserve the specified attachment markers, "
    "cut bonds, unedited connectivity, and assigned stereochemistry. Do not introduce "
    "unspecified stereocenters. Treat compactness as a preference, not a requirement "
    "that phosphorus substituents be symmetric."
)
