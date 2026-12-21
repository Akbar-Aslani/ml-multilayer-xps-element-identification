"""Generate a reproducible synthetic XPS depth-profile dataset.

Educational forward model only; not a substitute for SESSA or experimental XPS.
Peak positions, chemical shifts, attenuation and backgrounds are simplified.
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = ["O", "Al", "Si", "Ti", "Cr", "Fe", "Ni", "Cu", "Zn"]
LINES = {"O": 531.0, "Al": 74.5, "Si": 103.3, "Ti": 458.5,
         "Cr": 576.5, "Fe": 710.8, "Ni": 854.0, "Cu": 932.7, "Zn": 1021.8}
# (spin-orbit separation eV, secondary/main integrated-area ratio); illustrative.
DOUBLET = {"Al": (0.44, 0.50), "Si": (0.60, 0.50), "Ti": (5.7, 0.50),
           "Cr": (9.0, 0.50), "Fe": (13.1, 0.50), "Ni": (17.3, 0.50),
           "Cu": (19.8, 0.50), "Zn": (23.1, 0.50)}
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
LABEL_THRESHOLD = 0.02


def add_gaussian(y, energy, center, sigma, area):
    y += area * np.exp(-0.5 * ((energy - center) / sigma) ** 2) / (
        sigma * np.sqrt(2.0 * np.pi)
    )


def material_weights_at_depth(depth, stack, boundaries, total_depth,
                              interface_width, attenuation_length):
    """Approximate the material mixture sampled at a sputter depth."""
    offsets = np.arange(-5.0, 12.0001, 0.5)
    weights = np.exp(-0.5 * (offsets / interface_width) ** 2)
    weights *= np.where(offsets >= 0,
                        np.exp(-np.maximum(offsets, 0) / attenuation_length), 1.0)
    weights /= weights.sum()
    result = {name: 0.0 for name in MATERIALS}
    for offset, weight in zip(offsets, weights):
        z = np.clip(depth + offset, 0.0, total_depth - 1e-6)
        idx = min(int(np.searchsorted(boundaries, z, side="right")), 2)
        result[stack[idx]] += float(weight)
    return result


def make_spectrum(energy, material_weights, rng, sample_shift, sensitivities,
                  sigma, background_level, counts_scale):
    """Sum separate chemical-environment peaks, then apply counting/readout noise."""
    expected = np.zeros_like(energy, dtype=float)

    # Keep chemical environments separate: do not average shifts from adjacent layers.
    for material, weight in material_weights.items():
        if weight <= 0:
            continue
        formula, shifts = MATERIALS[material]
        total_atoms = sum(formula.values())
        for element, count in formula.items():
            atomic_fraction = count / total_atoms
            center = (LINES[element] + shifts.get(element, 0.0) + sample_shift
                      + rng.normal(0.0, 0.06))
            area = weight * atomic_fraction * sensitivities[element] * rng.uniform(0.92, 1.08)
            if element in DOUBLET:
                split, secondary_ratio = DOUBLET[element]
                add_gaussian(expected, energy, center, sigma,
                             area / (1.0 + secondary_ratio))
                add_gaussian(expected, energy, center + split, sigma,
                             area * secondary_ratio / (1.0 + secondary_ratio))
            else:
                add_gaussian(expected, energy, center, sigma, area)

            # Simplified inelastic-loss tail; not a Tougaard background.
            tail = np.where(energy >= center, np.exp(-(energy - center) / 18.0), 0.0)
            expected += 0.012 * area * tail / 18.0

    expected += background_level * (0.75 + 0.25 * energy / energy.max())
    expected += 0.0000025 * energy

    # Poisson counting statistics plus a small additive readout-noise term.
    counts = rng.poisson(np.clip(expected * counts_scale, 0.0, None))
    noisy = counts / counts_scale
    noisy += rng.normal(0.0, background_level * 0.05, size=energy.size)
    return np.clip(noisy, 0.0, None)


def main(seed=20261221, n_samples=180):
    rng = np.random.default_rng(seed)
    energy = np.arange(0.0, 1100.0001, 0.2)
    rows, metadata = [], []

    fractions_by_material = {}
    for material, (formula, _) in MATERIALS.items():
        total = sum(formula.values())
        fractions_by_material[material] = {
            el: formula.get(el, 0) / total for el in ELEMENTS
        }

    for sid in range(n_samples):
        stack = []
        while len(stack) < 3:
            candidate = str(rng.choice(list(MATERIALS)))
            if not stack or candidate != stack[-1]:
                stack.append(candidate)

        thicknesses = rng.uniform(7.0, 15.0, 3)
        boundaries = np.cumsum(thicknesses)
        total_depth = float(boundaries[-1])
        depths = np.arange(0.5, total_depth, 2.0)
        sample_shift = rng.normal(0.0, 0.22)
        sigma = rng.uniform(0.65, 1.05)
        background_level = rng.uniform(0.004, 0.010)
        sensitivities = {el: rng.uniform(0.75, 1.25) for el in ELEMENTS}
        attenuation_length = rng.uniform(1.8, 3.2)
        interface_width = rng.uniform(0.35, 1.0)
        counts_scale = rng.uniform(2.0e4, 5.0e4)

        for depth in depths:
            layer_idx = min(int(np.searchsorted(boundaries, depth, side="right")), 2)
            weights = material_weights_at_depth(
                depth, stack, boundaries, total_depth,
                interface_width, attenuation_length
            )
            # Continuous element fractions in the information depth.
            fractions = {el: 0.0 for el in ELEMENTS}
            for material, weight in weights.items():
                for el in ELEMENTS:
                    fractions[el] += weight * fractions_by_material[material][el]

            spectrum = make_spectrum(
                energy, weights, rng, sample_shift, sensitivities,
                sigma, background_level, counts_scale
            )
            row = {
                "sample_id": f"S{sid:03d}",
                "sputter_depth_nm": round(float(depth), 2),
                "layer_index": layer_idx,
                "layer_material": stack[layer_idx],
            }
            # Labels now correspond to simulated spectral contributors, not just
            # the nominal layer at the current sputter depth.
            row.update({f"y_{el}": int(fractions[el] >= LABEL_THRESHOLD)
                        for el in ELEMENTS})
            row.update({f"fraction_{el}": fractions[el] for el in ELEMENTS})
            row.update({f"be_{e:.1f}": float(v) for e, v in zip(energy, spectrum)})
            rows.append(row)

        metadata.append({
            "sample_id": f"S{sid:03d}",
            "layer_1": stack[0], "layer_2": stack[1], "layer_3": stack[2],
            "thickness_1_nm": round(float(thicknesses[0]), 2),
            "thickness_2_nm": round(float(thicknesses[1]), 2),
            "thickness_3_nm": round(float(thicknesses[2]), 2),
            "boundary_1_nm": round(float(boundaries[0]), 2),
            "boundary_2_nm": round(float(boundaries[1]), 2),
            "simulator_seed": seed,
            "label_threshold_atomic_fraction": LABEL_THRESHOLD,
            "energy_step_eV": 0.2,
            "attenuation_length_nm": attenuation_length,
            "interface_width_nm": interface_width,
            "counts_scale": counts_scale,
        })

    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(
        data_dir / "synthetic_xps_depth_profiles.csv.gz",
        index=False, compression="gzip"
    )
    pd.DataFrame(metadata).to_csv(
        data_dir / "synthetic_stack_metadata.csv", index=False
    )
    print(f"Wrote {len(rows)} spectra from {n_samples} synthetic stacks.")
    print(f"{len(energy)} energy points per spectrum; step = 0.2 eV.")


if __name__ == "__main__":
    main()
