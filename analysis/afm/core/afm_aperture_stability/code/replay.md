# Reproduction notes

Use Python 3.12 with mpmath 1.3.0 and assertions enabled. This is a single job with no image or network inputs. A clean non-production copy can be run with the code directory as working directory, an existing empty directory named output, and the command below.

    python sector_stability.py output

The run-control worker supplies that directory in production. The immutable input list is frozen.json. All fractions are exact with integers encoded as integers or strings. CSV vectors use JSON. Direction and site indices start at zero. In optimal_certificates.csv, signed knots decrease, with squares stored and signs recovered from i versus d/2. In known_erasures.csv, counts of lost copies are ordered by direction, then by the order of sites in the design. Proof arrays contain one entry per surviving reading in that same order. Identical readings in the design have distinct raw indices. The common observed array for extremal witnesses is zero. An unbounded row gives a null perturbation of unit target and permits arbitrary scaling.

The high precision layout diagnostics store 68 significant digits. Reconstruct the exact generation sequence from the design and use more than 90 digits when checking conditioning. Standalone checks should interpolate with a different representation and solve full raw matrices including nuisance columns, verify indistinguishable worlds and contest the loss-cost lower bound. No independent verification is implied by a successful first pass.
