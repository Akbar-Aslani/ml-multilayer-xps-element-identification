"""Generate a reproducible, fully synthetic XPS-like multilayer dataset.

This is an educational forward model, not a substitute for SESSA or experimental spectra.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = ["O", "Al", "Si", "Ti", "Cr", "Fe", "Ni", "Cu", "Zn"]
# Approximate survey-region core-level anchors (eV); chemical shifts below are illustrative.
LINES = {"O": 531.0, "Al": 74.5, "Si": 103.3, "Ti": 458.5, "Cr": 576.5,
         "Fe": 710.8, "Ni": 854.0, "Cu": 932.7, "Zn": 1021.8}
# Approximate spin-orbit splitting and main:secondary area ratios for selected doublets.
DOUBLET = {
    "Al": (0.44, 0.50), "Si": (0.60, 0.50), "Ti": (5.7, 0.50),
    "Cr": (9.0, 0.50), "Fe": (13.1, 0.50), "Ni": (17.3, 0.50),
    "Cu": (19.8, 0.50), "Zn": (23.1, 0.50)
}
# Formula, illustrative chemical shift from elemental anchor, and material family.
MATERIALS = {
    "SiO2":  ({"Si": 1, "O": 2}, {"Si": 0.7, "O": 0.0}),
    "TiO2":  ({"Ti": 1, "O": 2}, {"Ti": 1.8, "O": 0.0}),
    "Al2O3": ({"Al": 2, "O": 3}, {"Al": 1.2, "O": 0.0}),
    "Fe2O3": ({"Fe": 2, "O": 3}, {"Fe": 1.5, "O": 0.0}),
    "NiO":   ({"Ni": 1, "O": 1}, {"Ni": 1.4, "O": 0.0}),
    "ZnO":   ({"Zn": 1, "O": 1}, {"Zn": 1.0, "O": 0.0}),
    "Cr2O3": ({"Cr": 2, "O": 3}, {"Cr": 1.4, "O": 0.0}),
    "Cu":    ({"Cu": 1}, {"Cu": 0.0}),
}

def gaussian(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)

def add_peak(spectrum, energy, center, sigma, area):
    """Add a normalized Gaussian peak."""
    spectrum += area * gaussian(energy, center, sigma) / (sigma * np.sqrt(2*np.pi))

def make_spectrum(energy, elemental_fractions, chemical_shifts, rng, sample_shift,
                  sensitivity, sigma, background_level):
    """Create a survey spectrum with illustrative shifts, doublets and inelastic tails."""
    y = np.zeros_like(energy, dtype=float)
    for el, fraction in elemental_fractions.items():
        if fraction <= 0:
            continue
        center = LINES[el] + chemical_shifts.get(el, 0.0) + sample_shift + rng.normal(0, 0.06)
        area = fraction * sensitivity[el] * rng.uniform(0.88, 1.12)
        if el in DOUBLET:
            split, secondary_ratio = DOUBLET[el]
            add_peak(y, energy, center, sigma, area / (1 + secondary_ratio))
            add_peak(y, energy, center + split, sigma, area * secondary_ratio / (1 + secondary_ratio))
        else:
            add_peak(y, energy, center, sigma, area)
        # Broad low-amplitude tail as a crude inelastic-loss contribution.
        tail = np.where(energy >= center, np.exp(-(energy-center)/18.0), 0.0)
        y += 0.012 * area * tail / (18.0)
    # Smooth sloping background; deliberately not a full Shirley/Tougaard treatment.
    y += background_level * (0.75 + 0.25 * energy / energy.max())
    y += 0.0000025 * energy
    y += rng.normal(0, background_level * 0.22, size=energy.size)
    return np.clip(y, 0, None)

def main(seed=20261221, n_samples=180):
    rng = np.random.default_rng(seed)
    energy = np.arange(0.0, 1100.1, 0.2)
    rows, metadata = [], []
    formula_fractions = {}
    for material, (formula, _) in MATERIALS.items():
        total = sum(formula.values())
        formula_fractions[material] = {el: formula.get(el, 0) / total for el in ELEMENTS}

    for sid in range(n_samples):
        stack = []
        while len(stack) < 3:
            candidate = str(rng.choice(list(MATERIALS)))
            if not stack or candidate != stack[-1]:
                stack.append(candidate)
        thicknesses = rng.uniform(7.0, 15.0, 3)
        boundaries = np.cumsum(thicknesses)
        total_depth = boundaries[-1]
        depths = np.arange(0.5, total_depth, 2.0)
        sample_shift = rng.normal(0.0, 0.22)  # illustrative charging/calibration offset
        sigma = rng.uniform(0.65, 1.05)
        background_level = rng.uniform(0.004, 0.010)
        sensitivity = {el: rng.uniform(0.75, 1.25) for el in ELEMENTS}
        attenuation_length = rng.uniform(1.8, 3.2)
        interface_width = rng.uniform(0.35, 1.0)  # depth-resolution/roughness proxy

        for depth in depths:
            layer_idx = min(int(np.searchsorted(boundaries, depth, side="right")), 2)
            # Gaussian-smoothed depth response around the sputtered surface.
            offsets = np.arange(-5.0, 12.1, 0.5)
            weights = np.exp(-0.5 * (offsets / interface_width) ** 2)
            weights *= np.where(offsets >= 0, np.exp(-np.maximum(offsets, 0)/attenuation_length), 1.0)
            weights /= weights.sum()
            fractions = {el: 0.0 for el in ELEMENTS}
            shifts = {el: 0.0 for el in ELEMENTS}
            for offset, weight in zip(offsets, weights):
                z = np.clip(depth + offset, 0.0, total_depth - 1e-5)
                idx = min(int(np.searchsorted(boundaries, z, side="right")), 2)
                mat = stack[idx]
                _, mat_shifts = MATERIALS[mat]
                for el in ELEMENTS:
                    f = formula_fractions[mat][el]
                    fractions[el] += weight * f
                    shifts[el] += weight * f * mat_shifts.get(el, 0.0)
            # Convert weighted shifts to per-element average shifts.
            shifts = {el: shifts[el] / fractions[el] if fractions[el] > 0 else 0.0 for el in ELEMENTS}
            spectrum = make_spectrum(energy, fractions, shifts, rng, sample_shift,
                                     sensitivity, sigma, background_level)
            row = {"sample_id": f"S{sid:03d}", "sputter_depth_nm": round(float(depth), 2),
                   "layer_index": layer_idx, "layer_material": stack[layer_idx]}
            row.update({f"y_{el}": int(MATERIALS[stack[layer_idx]][0].get(el, 0) > 0) for el in ELEMENTS})
            row.update({f"be_{int(e)}": float(v) for e, v in zip(energy, spectrum)})
            rows.append(row)

        metadata.append({
            "sample_id": f"S{sid:03d}", "layer_1": stack[0], "layer_2": stack[1], "layer_3": stack[2],
            "thickness_1_nm": round(float(thicknesses[0]), 2),
            "thickness_2_nm": round(float(thicknesses[1]), 2),
            "thickness_3_nm": round(float(thicknesses[2]), 2),
            "simulator_seed": seed
        })

    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(data_dir / "synthetic_xps_depth_profiles.csv.gz",
                              index=False, compression="gzip")
    pd.DataFrame(metadata).to_csv(data_dir / "synthetic_stack_metadata.csv", index=False)
    print(f"Wrote {len(rows)} spectra from {n_samples} synthetic stacks.")

if __name__ == "__main__":
    main()
