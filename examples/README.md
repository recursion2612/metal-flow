# Examples

Demonstration and reference scripts illustrating core features of the optimization frameworks.

---

## Catalog

### 1. `palace_frequency_optimization.py`

Demonstrates how to optimize Coplanar Waveguide (CPW) and resonator trace widths to match a target resonant frequency using the surrogate-assisted Brent optimizer (`Opt.frequency_optimiser`).

**Highlights:**
- Runs a standalone mathematical surrogate demonstration (PCHIP + Brent root finding) without requiring Palace or Qiskit Metal.
- Provides the template for running live Qiskit Metal + AWS Palace eigenmode optimization on real chip designs.

**Run:**
```bash
python examples/palace_frequency_optimization.py
```
